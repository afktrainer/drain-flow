// Copyright Nicholas Harring. All rights reserved.
//
// This program is free software: you can redistribute it and/or modify it under
// the terms of the Server Side Public License, version 1, as published by MongoDB, Inc.
// This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY;
// without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
// See the Server Side Public License for more details. You should have received a copy of the
// Server Side Public License along with this program.
// If not, see <http://www.mongodb.com/licensing/server-side-public-license>.

use std::collections::HashMap;
use std::sync::Arc;
use std::thread;

use anyhow::Error;
use parking_lot::RwLock;
use regex::Regex;
use tracing::{debug, instrument};
use uuid::Uuid;

use crate::drains::api::Drain;
use crate::log_group::LogGroup;
use crate::record::Record;

/// Configuration for the differential drain
#[derive(Debug, Clone)]
pub struct DifferentialDrainConfig {
    /// Similarity threshold for clustering (0.0 to 1.0)
    pub similarity_threshold: f64,
    /// Maximum depth of the tree structure
    pub max_depth: usize,
    /// Maximum number of children per node
    pub max_children: usize,
    /// Domain-specific regex patterns for preprocessing
    pub domain_patterns: Vec<Regex>,
}

impl Default for DifferentialDrainConfig {
    fn default() -> Self {
        Self {
            similarity_threshold: 0.5,
            max_depth: 4,
            max_children: 100,
            domain_patterns: Vec::new(),
        }
    }
}

/// Internal representation of a log cluster
#[derive(Clone, Debug)]
struct InternalCluster {
    id: Uuid,
    template: Vec<String>,
    wildcards: Vec<usize>,
    examples: Vec<Record>,
    count: usize,
}

impl InternalCluster {
    fn new(record: Record) -> Self {
        let template: Vec<String> = record.clone().into_iter().collect();
        Self {
            id: record.uid,
            template,
            wildcards: Vec::new(),
            examples: vec![record],
            count: 1,
        }
    }

    fn add_example(&mut self, record: Record) {
        // Discover wildcards by comparing with the new record
        let new_tokens: Vec<String> = record.clone().into_iter().collect();
        
        for (idx, (template_token, new_token)) in self.template.iter().zip(new_tokens.iter()).enumerate() {
            if template_token != new_token && !self.wildcards.contains(&idx) {
                self.wildcards.push(idx);
            }
        }
        
        self.examples.push(record);
        self.count += 1;
    }

    fn to_log_group(&self) -> LogGroup {
        let mut group = LogGroup::new(self.examples[0].clone());
        for example in self.examples.iter().skip(1) {
            group.add_example(example.clone());
        }
        group
    }

    fn similarity_score(&self, record: &Record) -> f64 {
        let record_tokens: Vec<String> = record.clone().into_iter().collect();
        
        if self.template.len() != record_tokens.len() {
            return 0.0;
        }
        
        let mut matches = 0;
        for (idx, (template_token, record_token)) in self.template.iter().zip(record_tokens.iter()).enumerate() {
            if self.wildcards.contains(&idx) || template_token == record_token {
                matches += 1;
            }
        }
        
        matches as f64 / self.template.len() as f64
    }
}

/// The main differential drain structure
pub struct DifferentialDrain {
    config: DifferentialDrainConfig,
    clusters: Arc<RwLock<HashMap<Uuid, InternalCluster>>>,
    pending_records: Arc<RwLock<Vec<Record>>>,
    #[allow(dead_code)]
    worker_handle: Option<thread::JoinHandle<()>>,
    shutdown_signal: Arc<RwLock<bool>>,
}

impl std::fmt::Debug for DifferentialDrain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DifferentialDrain")
            .field("config", &self.config)
            .field("clusters_count", &self.clusters.read().len())
            .field("pending_count", &self.pending_records.read().len())
            .field("has_worker", &self.worker_handle.is_some())
            .field("shutdown_signal", &*self.shutdown_signal.read())
            .finish()
    }
}

impl DifferentialDrain {
    /// Creates a new DifferentialDrain with the given configuration
    #[instrument(skip(config))]
    pub fn new(config: DifferentialDrainConfig) -> Result<Self, Error> {
        Ok(Self {
            config,
            clusters: Arc::new(RwLock::new(HashMap::new())),
            pending_records: Arc::new(RwLock::new(Vec::new())),
            worker_handle: None,
            shutdown_signal: Arc::new(RwLock::new(false)),
        })
    }

    /// Creates a new DifferentialDrain with default configuration
    pub fn with_defaults() -> Result<Self, Error> {
        Self::new(DifferentialDrainConfig::default())
    }

    /// Process pending records using simple clustering (without differential dataflow for now)
    /// This is a simplified implementation to get things working
    #[instrument(skip(self))]
    #[allow(dead_code)]
    fn process_pending(&mut self) {
        let records = {
            let mut pending = self.pending_records.write();
            std::mem::take(&mut *pending)
        };

        for record in records {
            self.cluster_record(record);
        }
    }

    /// Cluster a single record
    #[instrument(skip(self, record))]
    fn cluster_record(&mut self, record: Record) -> bool {
        let mut clusters = self.clusters.write();
        
        // Find the best matching cluster
        let mut best_match: Option<(Uuid, f64)> = None;
        
        for (cluster_id, cluster) in clusters.iter() {
            let score = cluster.similarity_score(&record);
            if score >= self.config.similarity_threshold {
                if let Some((_, best_score)) = best_match {
                    if score > best_score {
                        best_match = Some((*cluster_id, score));
                    }
                } else {
                    best_match = Some((*cluster_id, score));
                }
            }
        }
        
        if let Some((cluster_id, _)) = best_match {
            // Add to existing cluster
            if let Some(cluster) = clusters.get_mut(&cluster_id) {
                cluster.add_example(record);
                return false;
            }
        }
        
        // Create new cluster
        let new_cluster = InternalCluster::new(record);
        let cluster_id = new_cluster.id;
        clusters.insert(cluster_id, new_cluster);
        true
    }

    /// Tokenize a log line
    #[instrument(skip(self, line))]
    #[allow(dead_code)]
    fn tokenize(&self, line: &str) -> Vec<String> {
        // Apply domain patterns if any
        let mut processed = line.to_string();
        for pattern in &self.config.domain_patterns {
            processed = pattern.replace_all(&processed, "<*>").to_string();
        }
        
        // Simple tokenization by whitespace
        processed.split_whitespace()
            .map(|s| s.to_string())
            .collect()
    }
}

impl Drain for DifferentialDrain {
    #[instrument(skip(self, line))]
    fn process_line(&mut self, line: String) -> Result<bool, Error> {
        if line.is_empty() {
            return Ok(false);
        }

        debug!("Processing line: {}", line);
        
        // Create a Record from the line
        let record = Record::new(line);
        
        // Process immediately for simplicity
        let is_new = self.cluster_record(record.clone());
        
        Ok(is_new)
    }

    #[instrument(skip(self))]
    fn collect_log_groups(&self) -> Vec<LogGroup> {
        let clusters = self.clusters.read();
        clusters
            .values()
            .map(|cluster| cluster.to_log_group())
            .collect()
    }
}

impl Drop for DifferentialDrain {
    fn drop(&mut self) {
        // Signal shutdown
        *self.shutdown_signal.write() = true;
        
        // Wait for worker thread if it exists
        if let Some(handle) = self.worker_handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectral::prelude::*;

    #[test]
    fn test_differential_drain_creation() {
        let config = DifferentialDrainConfig::default();
        let drain = DifferentialDrain::new(config);
        assert_that(&drain).is_ok();
    }

    #[test]
    fn test_differential_drain_with_defaults() {
        let drain = DifferentialDrain::with_defaults();
        assert_that(&drain).is_ok();
    }

    #[test]
    fn test_process_empty_line() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        let result = drain.process_line(String::new());
        assert_that(&result).is_ok();
        assert_that(&result.unwrap()).is_equal_to(false);
    }

    #[test]
    fn test_process_single_line() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        let result = drain.process_line("Test log message".to_string());
        assert_that(&result).is_ok();
        assert_that(&result.unwrap()).is_equal_to(true); // First line creates new cluster
    }

    #[test]
    fn test_process_similar_lines() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        let result1 = drain.process_line("Error occurred at line 123".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true); // New cluster
        
        let result2 = drain.process_line("Error occurred at line 456".to_string());
        assert_that(&result2).is_ok();
        assert_that(&result2.unwrap()).is_equal_to(false); // Added to existing cluster
    }

    #[test]
    fn test_process_different_lines() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        let result1 = drain.process_line("User login successful".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true); // New cluster
        
        let result2 = drain.process_line("Database connection failed".to_string());
        assert_that(&result2).is_ok();
        assert_that(&result2.unwrap()).is_equal_to(true); // Different, new cluster
    }

    #[test]
    fn test_collect_log_groups() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        drain.process_line("Message 1".to_string()).unwrap();
        drain.process_line("Message 2".to_string()).unwrap();
        drain.process_line("Message 1 variant".to_string()).unwrap();
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.is_empty()).is_equal_to(false);
        assert_that(&groups.len()).is_greater_than_or_equal_to(2);
    }

    #[test]
    fn test_with_domain_patterns() {
        let mut config = DifferentialDrainConfig::default();
        config.domain_patterns = vec![
            Regex::new(r"\d+").unwrap(), // Replace numbers
        ];
        
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        let result1 = drain.process_line("Error code 123 occurred".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true);
        
        let result2 = drain.process_line("Error code 456 occurred".to_string());
        assert_that(&result2).is_ok();
        // Should be added to same cluster due to pattern matching
        assert_that(&result2.unwrap()).is_equal_to(false);
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.len()).is_equal_to(1);
    }

    #[test]
    fn test_similarity_threshold() {
        let mut config = DifferentialDrainConfig::default();
        config.similarity_threshold = 0.8; // Higher threshold
        
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        // These lines are somewhat similar but not 80% similar
        let result1 = drain.process_line("User alice logged in successfully".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true);
        
        let result2 = drain.process_line("User bob logged out successfully".to_string());
        assert_that(&result2).is_ok();
        // Should create new cluster due to low similarity
        assert_that(&result2.unwrap()).is_equal_to(true);
    }

    #[test]
    fn test_cluster_examples() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        // Add multiple similar messages
        drain.process_line("Connection from 192.168.1.1 established".to_string()).unwrap();
        drain.process_line("Connection from 192.168.1.2 established".to_string()).unwrap();
        drain.process_line("Connection from 192.168.1.3 established".to_string()).unwrap();
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.len()).is_equal_to(1);
        
        let group = &groups[0];
        assert_that(&group.examples().len()).is_equal_to(2); // First becomes base, rest are examples
    }

    #[test]
    fn test_tokenization() {
        let config = DifferentialDrainConfig::default();
        let drain = DifferentialDrain::new(config).unwrap();
        
        let tokens = drain.tokenize("This is a test message");
        assert_that(&tokens.len()).is_equal_to(5);
        assert_that(&tokens[0]).is_equal_to("This".to_string());
        assert_that(&tokens[4]).is_equal_to("message".to_string());
    }

    #[test]
    fn test_tokenization_with_patterns() {
        let mut config = DifferentialDrainConfig::default();
        config.domain_patterns = vec![
            Regex::new(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b").unwrap(), // IP addresses
        ];
        
        let drain = DifferentialDrain::new(config).unwrap();
        
        let tokens = drain.tokenize("Connection from 192.168.1.1 established");
        assert_that(&tokens).contains(String::from("<*>"));
    }

    #[test]
    fn test_multiple_wildcards() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        drain.process_line("User alice from 192.168.1.1 logged in".to_string()).unwrap();
        drain.process_line("User bob from 192.168.1.2 logged in".to_string()).unwrap();
        drain.process_line("User charlie from 192.168.1.3 logged in".to_string()).unwrap();
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.len()).is_equal_to(1);
        
        // The cluster should have discovered wildcards at positions for username and IP
        let clusters = drain.clusters.read();
        let cluster = clusters.values().next().unwrap();
        assert_that(&cluster.wildcards.len()).is_greater_than_or_equal_to(2);
    }

    #[test]
    fn test_exact_match_lines() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        let result1 = drain.process_line("Exact same message".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true);
        
        let result2 = drain.process_line("Exact same message".to_string());
        assert_that(&result2).is_ok();
        assert_that(&result2.unwrap()).is_equal_to(false); // Should match existing
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.len()).is_equal_to(1);
    }

    #[test]
    fn test_length_mismatch() {
        let config = DifferentialDrainConfig::default();
        let mut drain = DifferentialDrain::new(config).unwrap();
        
        let result1 = drain.process_line("Short message".to_string());
        assert_that(&result1).is_ok();
        assert_that(&result1.unwrap()).is_equal_to(true);
        
        let result2 = drain.process_line("This is a much longer message with more tokens".to_string());
        assert_that(&result2).is_ok();
        assert_that(&result2.unwrap()).is_equal_to(true); // Different length, new cluster
        
        let groups = drain.collect_log_groups();
        assert_that(&groups.len()).is_equal_to(2);
    }
}


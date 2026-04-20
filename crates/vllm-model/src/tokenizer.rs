use std::collections::HashMap;
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Tokenizer {
    vocab: HashMap<String, i32>,
    pub vocab_size: usize,
}

impl Tokenizer {
    pub fn from_file(path: &str) -> Result<Self, crate::ModelError> {
        let content = std::fs::read_to_string(path)?;
        let tokenizer: serde_json::Value = serde_json::from_str(&content)?;
        
        let mut vocab = HashMap::new();
        
        if let Some(model) = tokenizer.get("model") {
            if let Some(vocab_map) = model.get("vocab") {
                if let Some(obj) = vocab_map.as_object() {
                    for (key, value) in obj {
                        if let Some(id) = value.as_i64() {
                            vocab.insert(key.clone(), id as i32);
                        }
                    }
                }
            }
        }
        
        let vocab_size = vocab.len();
        
        Ok(Self { vocab, vocab_size })
    }
    
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut tokens = Vec::new();
        let mut remaining = text;
        
        while !remaining.is_empty() {
            let mut best_match = None;
            let mut best_len = 0;
            
            for (word, id) in &self.vocab {
                if remaining.starts_with(word) && word.len() > best_len {
                    best_match = Some(id);
                    best_len = word.len();
                }
            }
            
            if let Some(id) = best_match {
                tokens.push(*id);
                remaining = &remaining[best_len..];
            } else {
                remaining = &remaining[1..];
            }
        }
        
        tokens
    }
    
    pub fn decode(&self, tokens: &[i32]) -> String {
        let mut result = String::new();
        
        let id_to_word: HashMap<i32, &String> = self.vocab.iter()
            .map(|(k, v)| (*v, k))
            .collect();
        
        for token in tokens {
            if let Some(word) = id_to_word.get(token) {
                result.push_str(word);
            }
        }
        
        result
    }
}
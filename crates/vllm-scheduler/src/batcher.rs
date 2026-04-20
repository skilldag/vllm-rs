use crate::request::Request;

#[derive(Debug, Clone)]
pub struct Batcher {
    requests: Vec<Request>,
    batch_size: usize,
}

impl Batcher {
    pub fn new(requests: Vec<Request>) -> Self {
        let batch_size = requests.len();
        Self {
            requests,
            batch_size,
        }
    }
    
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }
    
    pub fn requests(&self) -> &[Request] {
        &self.requests
    }
    
    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }
    
    pub fn max_prompt_len(&self) -> usize {
        self.requests.iter()
            .map(|r| r.prompt.len())
            .max()
            .unwrap_or(0)
    }
    
    pub fn total_output_len(&self) -> usize {
        self.requests.iter()
            .map(|r| r.output_len)
            .sum()
    }
}
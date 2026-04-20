use std::collections::VecDeque;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    Pending,
    Prefill,
    Decode,
    Finished,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct Request {
    pub id: String,
    pub prompt: Vec<i32>,
    pub max_tokens: usize,
    pub generated: Vec<i32>,
    pub state: RequestState,
    pub input_len: usize,
    pub output_len: usize,
    pub arrival_time: u64,
}

impl Request {
    pub fn new(prompt: Vec<i32>, max_tokens: usize) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            prompt,
            max_tokens,
            generated: Vec::new(),
            state: RequestState::Pending,
            input_len: 0,
            output_len: 0,
            arrival_time: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs(),
        }
    }
    
    pub fn is_finished(&self) -> bool {
        self.output_len >= self.max_tokens || self.state == RequestState::Finished
    }
}

pub struct RequestQueue {
    queue: VecDeque<Request>,
}

impl RequestQueue {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
        }
    }
    
    pub fn push(&mut self, request: Request) {
        self.queue.push_back(request);
    }
    
    pub fn pop(&mut self) -> Option<Request> {
        self.queue.pop_front()
    }
    
    pub fn len(&self) -> usize {
        self.queue.len()
    }
    
    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }
}

impl Default for RequestQueue {
    fn default() -> Self {
        Self::new()
    }
}
use crate::request::{Request, RequestQueue, RequestState};
use crate::batcher::Batcher;
use crate::SchedulerError;

#[allow(dead_code)]
pub struct Scheduler {
    max_num_seqs: usize,
    max_model_len: usize,
    prefill_queue: RequestQueue,
    decode_queue: RequestQueue,
    kv_cache_memory: usize,
    used_memory: usize,
}

impl Scheduler {
    pub fn new(max_num_seqs: usize, max_model_len: usize, kv_cache_memory: usize) -> Self {
        Self {
            max_num_seqs,
            max_model_len,
            prefill_queue: RequestQueue::new(),
            decode_queue: RequestQueue::new(),
            kv_cache_memory,
            used_memory: 0,
        }
    }
    
    pub fn add_request(&mut self, request: Request) -> Result<(), SchedulerError> {
        let estimated_mem = request.prompt.len() * 128;
        
        if self.used_memory + estimated_mem > self.kv_cache_memory {
            return Err(SchedulerError::OutOfMemory("Not enough KV cache".to_string()));
        }
        
        self.prefill_queue.push(request);
        self.used_memory += estimated_mem;
        Ok(())
    }
    
    pub fn get_prefill_batch(&mut self) -> Option<Batcher> {
        if self.prefill_queue.is_empty() {
            return None;
        }
        
        let batch_size = self.max_num_seqs.min(self.prefill_queue.len());
        let mut requests = Vec::new();
        
        for _ in 0..batch_size {
            if let Some(mut req) = self.prefill_queue.pop() {
                req.state = RequestState::Prefill;
                requests.push(req);
            }
        }
        
        if requests.is_empty() {
            None
        } else {
            Some(Batcher::new(requests))
        }
    }
    
    pub fn get_decode_batch(&mut self) -> Option<Batcher> {
        if self.decode_queue.is_empty() {
            return None;
        }
        
        let batch_size = self.max_num_seqs.min(self.decode_queue.len());
        let mut requests = Vec::new();
        
        for _ in 0..batch_size {
            if let Some(mut req) = self.decode_queue.pop() {
                req.state = RequestState::Decode;
                requests.push(req);
            }
        }
        
        if requests.is_empty() {
            None
        } else {
            Some(Batcher::new(requests))
        }
    }
    
    pub fn migrate_to_decode(&mut self, requests: Vec<Request>) {
        for mut req in requests {
            req.state = RequestState::Decode;
            self.decode_queue.push(req);
        }
    }
    
    pub fn finish_request(&mut self, request: &Request) {
        let mem_to_free = (request.input_len + request.output_len) * 128;
        self.used_memory = self.used_memory.saturating_sub(mem_to_free);
    }
    
    pub fn available_memory(&self) -> usize {
        self.kv_cache_memory - self.used_memory
    }
}
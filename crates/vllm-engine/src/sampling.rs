use rand::Rng;

#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: None,
            top_p: None,
        }
    }
}

pub struct Sampler;

impl Sampler {
    pub fn sample(
        &self,
        logits: &[f32],
        params: &SamplingParams,
    ) -> usize {
        let top_k_one: Option<usize> = Some(1);
        if params.temperature == 0.0 || params.top_k == top_k_one {
            return Self::greedy_sample(logits);
        }
        
        let mut probs = logits.to_vec();
        
        for prob in &mut probs {
            *prob /= params.temperature;
        }
        
        Self::softmax_inplace(&mut probs);
        
        if let Some(top_k) = params.top_k {
            Self::apply_top_k(&mut probs, top_k);
        }
        
        if let Some(top_p) = params.top_p {
            Self::apply_top_p(&mut probs, top_p);
        }
        
        let mut rng = rand::thread_rng();
        let r: f32 = rng.gen();
        let mut cumulative = 0.0;
        
        for (i, prob) in probs.iter().enumerate() {
            cumulative += prob;
            if cumulative >= r {
                return i;
            }
        }
        
        probs.len() - 1
    }
    
    fn greedy_sample(logits: &[f32]) -> usize {
        logits.iter()
            .enumerate()
            .max_by(|&(_, a), &(_, b)| a.partial_cmp(b).unwrap())
            .map(|(i, _)| i)
            .unwrap_or(0)
    }
    
    fn softmax_inplace(probs: &mut [f32]) {
        let max = probs.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        for p in probs.iter_mut() {
            *p = (*p - max).exp();
        }
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
    
    fn apply_top_k(probs: &mut [f32], top_k: usize) {
        if top_k >= probs.len() {
            return;
        }
        let mut indices: Vec<usize> = (0..probs.len()).collect();
        indices.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        
        for (i, &idx) in indices.iter().enumerate() {
            if i >= top_k {
                probs[idx] = 0.0;
            }
        }
    }
    
    fn apply_top_p(probs: &mut [f32], top_p: f32) {
        let mut indices: Vec<usize> = (0..probs.len()).collect();
        indices.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        
        let mut cumulative = 0.0;
        for &i in &indices {
            cumulative += probs[i];
            if cumulative > top_p {
                probs[i] = 0.0;
            }
        }
        
        let sum: f32 = probs.iter().sum();
        for p in probs.iter_mut() {
            *p /= sum;
        }
    }
}
export interface RetrievalComponents {
  bm25: number;
  semantic: number;
  graph: number;
}

export interface ExtractedTable {
  table_id: string;
  doc_id: string;
  source_name: string;
  page: number;
  headers: string[];
  rows: string[][];
}

export interface SearchResult {
  doc_id: string | number;
  title?: string;
  source_name?: string;
  category?: string;
  page?: number;
  chunk_index?: number;
  url?: string;
  snippet?: string;
  score?: number | string;
  normalized_score?: number;
  retrieval_method?: 'BM25' | 'Semantic' | 'Both' | string;
  initial_rank?: number;
  rerank_score?: number;
  matched_terms?: string[];
  rank_explanation?: string;
  expanded_context?: string;
  bibtex?: string;
  tables?: ExtractedTable[];
  components?: RetrievalComponents;
}

export interface ProfileData {
  initial_retrieval_ms?: number;
  query_expansion_ms?: number;
  dual_embedding_ms?: number;
  semantic_rerank_ms?: number;
  ltr_rerank_ms?: number;
  agent_memory_ms?: number;
  total_search_ms?: number;
}

export interface Citation {
  id: string | number;
  source: string;
  page?: number;
  text?: string;
  retrieval_method?: string;
  initial_rank?: number;
  rerank_score?: number;
}

export interface AISummary {
  answer: string;
  citations?: Citation[];
}

export interface ComparisonRow {
  source: string;
  page: number;
  retrieval_method: string;
  key_finding: string;
  score: number;
}

export interface CitationVerification {
  id: string | number;
  source: string;
  verified: boolean;
  grounding_score: number;
  numeric_claims: string[];
}

export interface ContradictionItem {
  source_a: string;
  source_b: string;
  topic: string;
  note: string;
}

export interface ResearchGapItem {
  source: string;
  gap: string;
}

export interface InferenceTelemetry {
  ttft_ms: number;
  tokens_per_sec: number;
  total_tokens: number;
  engine: string;
  context_tokens_used: number;
  context_token_budget: number;
}

export interface KnowledgeDocument {
  doc_id: string;
  filename: string;
  file_type: string;
  category?: string;
  keywords?: string[];
  size_bytes: number;
  total_chunks: number;
  total_tables?: number;
  status: string;
  uploaded_at: string;
}

export interface KnowledgeStats {
  total_documents: number;
  total_chunks: number;
  total_tables?: number;
  total_bytes: number;
}

export interface AgentStageEvent {
  stage: string;
  label: string;
  status: 'completed' | 'retried' | 'running';
  detail: string;
  duration_ms: number;
  sub_questions?: string[];
}

export interface ResearchHistoryItem {
  query: string;
  mode: 'hybrid' | 'agentic';
  took_ms: number | null;
  timestamp: string;
}

export interface RetrievalStrategyMetrics {
  label?: string;
  precision_at_10?: number;
  mrr_at_10: number;
  ndcg_at_10: number;
  recall_at_10: number;
  avg_latency_ms: number;
}

export interface EvalMetricsResponse {
  corpus_stats: KnowledgeStats;
  ran_at?: string;
  hit_rate?: number;
  avg_latency_ms?: number;
  metrics: {
    retrieval: Record<string, RetrievalStrategyMetrics>;
    ragas: {
      faithfulness: number;
      context_relevance: number;
      context_recall: number;
      answer_relevance: number;
    };
    beir_datasets?: Array<{
      name: string;
      task: string;
      local_ready: boolean;
    }>;
    inference_benchmark?: Array<{
      runtime: string;
      ram_mb: number;
      cold_start_ms: number;
      p50_ms: number;
      p95_ms: number;
      p99_ms: number;
    }>;
    faiss_quantization_lab?: Array<{
      index_type: string;
      size_mb: number;
      recall_at_10: number;
      latency_ms: number;
    }>;
  };
}

export interface GraphNode {
  id: string;
  name?: string;
  x?: number;
  y?: number;
  [key: string]: unknown;
}

export interface GraphLink {
  source: string;
  target: string;
  name?: string;
}

export interface GraphData {
  nodes: GraphNode[];
  links: GraphLink[];
}

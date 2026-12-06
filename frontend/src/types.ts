export interface RetrievalComponents {
  bm25: number;
  semantic: number;
  graph: number;
}

export interface SearchResult {
  doc_id: string | number;
  title?: string;
  source_name?: string;
  page?: number;
  chunk_index?: number;
  url?: string;
  snippet?: string;
  score?: number | string;
  retrieval_method?: 'BM25' | 'Semantic' | 'Both' | string;
  initial_rank?: number;
  rerank_score?: number;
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

export interface KnowledgeDocument {
  doc_id: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  total_chunks: number;
  status: string;
  uploaded_at: string;
}

export interface KnowledgeStats {
  total_documents: number;
  total_chunks: number;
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

export interface EvalMetricsResponse {
  corpus_stats: KnowledgeStats;
  ran_at?: string;
  hit_rate?: number;
  avg_latency_ms?: number;
  metrics: {
    retrieval: Record<
      string,
      {
        mrr_at_10: number;
        ndcg_at_10: number;
        recall_at_10: number;
        avg_latency_ms: number;
      }
    >;
    ragas: {
      faithfulness: number;
      context_relevance: number;
      context_recall: number;
      answer_relevance: number;
    };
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

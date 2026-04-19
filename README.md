# Advanced RAG Backend System

This project is a production-style Retrieval-Augmented Generation (RAG) backend built with FastAPI.

It goes beyond basic RAG by implementing a multi-stage retrieval pipeline including vector retrieval, reranking, and optimized context selection before generating the final LLM response.

##System Architecture

User Query  
↓  
Query Embedding  
↓  
Vector Retrieval (FAISS / Vector DB)  
↓  
Reranker (Relevance Optimization)  
↓  
Top-K Context Selection  
↓  
LLM (Answer Generation)  
↓  
Structured Response (Answer + Sources + Metadata)

 ##Key Features
 
 Dense Vector Retrieval using FAISS
 Reranking layer for improved relevance scoring
 LLM-based response generation
 Source tracking with metadata support
 FastAPI backend for high-performance API service
 Modular architecture (Router / Service / Schema separation)
 structured responses with sources and metadata




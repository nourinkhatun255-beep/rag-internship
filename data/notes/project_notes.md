# Project Notes

## Project Name
College Admission RAG Assistant

## Objective
The objective of this project is to build a Retrieval-Augmented Generation (RAG) chatbot that helps students by answering admission-related questions using official college documents instead of relying only on the knowledge of a language model.

## Domain
College Admission

## Target Users
- Students applying for admission
- Parents and guardians
- Admission office staff

## Knowledge Sources
- Admission Brochure
- Fee Structure
- Admission FAQ
- Courses Offered
- Contact Information

## Expected User Questions
1. What documents are required for admission?
2. What is the application deadline?
3. What courses are available?
4. What is the fee structure?
5. How can I contact the admission office?

## Technologies
- Python
- Retrieval-Augmented Generation (RAG)
- Embeddings
- Vector Database
- Large Language Model (LLM)

## Future Work
- Read PDF documents using Python.
- Extract text from documents.
- Split text into chunks.
- Generate embeddings.
- Store embeddings in a vector database.
- Retrieve relevant information based on user queries.
- Generate accurate, grounded responses.

## Expected Outcome
The chatbot should answer admission-related questions accurately by retrieving relevant information from official documents. If the requested information is not available in the documents, it should clearly inform the user instead of generating incorrect information.
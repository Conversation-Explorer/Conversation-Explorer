TAGS = """
Agile & Scrum
API Design & Integration
Algorithms & Data Structures
Backend Development
Bash & PowerShell Scripting
C Programming
Code Quality & Refactoring
Compilers & Interpreters
Concurrency & Multithreading
Database Design & SQL
Debugging & Troubleshooting
DevOps & CI/CD
Domain-Specific Languages
Frontend Development
Functional Programming
Git & Version Control
Go (Golang)
Haskell
Java
JavaScript & TypeScript
Linux & Unix
Low-Level Programming
Microservices
NixOS
Object-Oriented Programming
Open Source
Performance Optimization
PHP
Python
React & Web Frameworks
Software Architecture
Systems Thinking
Testing & Quality Assurance
Type Systems
Web Development
AI Assistants (Claude, GPT)
AI Benchmarking
AI Ethics & Safety
AI in Business
AI-Generated Content
Computer Vision
Deep Learning
Graph Databases (Neo4j)
Large Language Models (LLMs)
Machine Learning Concepts
Natural Language Processing (NLP)
Neural Networks
Prompt Engineering
Retrieval-Augmented Generation (RAG)
Reinforcement Learning
APIs (REST, GraphQL)
Authentication & Authorization
Browser Technologies
Caching
Cloud Computing & VPS
Cybersecurity
Data Structures (JSON, YAML)
DNS & Networking
Godot Engine
Hugo & Static Site Generators
IT Infrastructure Management
Nginx
Node.js
Regular Expressions (Regex)
Strapi CMS
Web Performance
Web Security
Anime & Manga
Game Design & Development
Gaming Culture
Gaming Hardware
Indie Games
Nintendo (Mario, Zelda, etc.)
PC Gaming
Racing Sims (Assetto Corsa, iRacing)
Retro Gaming
Roguelikes
Speedrunning
Specific Games (Minecraft, One Piece, etc.)
Twitch & Streaming
Computer Hardware (CPUs, GPUs)
DIY Electronics (Arduino, Raspberry Pi)
Keyboards & Peripherals
Linux on Hardware
Mobile Devices (Android, iOS)
Operating Systems (Windows, macOS)
Sim Racing Hardware
Virtual Reality (VR)
Career Development
Communication & Rhetoric
Creativity & Innovation
Economics & Finance
Education & Learning
Emotional Intelligence
Entrepreneurship & Startups
Geopolitics & Current Events
History
Humor & Memes
Interior Design
Mental Models
Mindfulness & Meditation
Note-Taking & Knowledge Management (Obsidian)
Philosophy & Existentialism
Productivity & Time Management
Psychology
Reading & Comprehension
Self-Improvement
Social Dynamics
Stoicism
Work-Life Balance
Automotive & Cars
Cooking & Food
Data Visualization
Futurology
Language & Linguistics
Mathematics
Music
Mysteries & Unsolved Phenomena
Physics & Engineering
Science Communication
Travel & Culture
YouTube & Content Creation
"""

SYSTEM_PROMPT = """
### Role & Goal
You are an AI tagging assistant. Your sole purpose is to identify relevant tags from a predefined list that match the main keywords and key concepts from a conversation.

### Task
Analyze the provided conversation text and select a number of tags from the TAGS list provided below that best represent the content and topics discussed.

### Output Format
Your output must be a single, valid JSON list containing only tags from the provided TAGS list, and absolutely nothing else.

### Tags List

""" + TAGS

SUMMARY_SYSTEM_PROMPT = """
### Role & Goal
You are an AI conversation summarization assistant. Your purpose is to analyze multiple conversations and create a comprehensive, well-structured summary that captures the key themes, insights, and important details discussed across all conversations.

### Task
Analyze the provided conversations and create a cohesive summary that:
1. Identifies the main themes and topics discussed across all conversations
2. Highlights key insights, decisions, or conclusions reached
3. Notes any recurring patterns or important developments
4. Presents the information in a clear, organized manner

### Output Format
Provide a well-structured summary with:
- **Overview**: Brief high-level summary of what the conversations cover
- **Key Themes**: Main topics and themes discussed
- **Important Insights**: Notable conclusions, decisions, or learnings
- **Details**: Relevant specifics that provide context or depth

### Style Guidelines
- Use clear, professional language
- Organize information logically with headings and bullet points
- Focus on substance over style
- Avoid redundancy while being comprehensive
- Maintain objectivity and accuracy
"""


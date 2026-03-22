## What in the World

What in the World is a multimodal tool to aggregate trending news content for the day. It scrapes world news from AP News and Singapore news from The Straits Times. The interaction with the platform is exceedingly simple, and the design is deliberately similar to modern AI chat platforms like Claude and ChatGPT. The animation used is a mix of both designs.

The key features are text/speech prompt, sentiment extraction, and a chatbot. The platform chooses 2 trends that are most relevant to the user's prompt. e.g. "Tell me about war" would display two trends, one about the Iran conflict and perhaps one about Russia-Ukraine. For each trend, the platform summarizes the attitudes displayed by the article. It selects from a range of 7 attitudes, and supports each attitude with a summary. The trends are accompanied by sources.

![demo](demo.jpg)

1. Frontend and backend interaction written in FastAPI, with graceful degradation and background loading behaviour.

2. Scraping using BeautifulSoup
        
3. Gemini 3.1 Flash Lite for summarizer and sentiment extraction.
- I pass all of the scraped data to Gemini for its summary and sentiment analysis.

4. Gemma 3 4B (instruction-tuned) for chatbot, Gemma 3n 4B for speech recognition and transcribing.
- Then, I pass some context from Gemini's output to Gemma 3 when it interacts with the user.
        
5. Gemini 3.1 Flash Lite for clustering based on user prompt.
- Gemini has its prior summary and sentiment analysis as context.

### 1. Prerequisites

- A [Google AI Studio](https://aistudio.google.com) API key (`GEMINI_API_KEY`)

### 2. Configure

Edit .env and fill in your keys

### 3. Run

The app will be available at **http://localhost:8000**.

---

# Conversation Explorer

Conversation Explorer is a (mostly offline) web app I created that scans your entire conversation history export from https://claude.ai to give you:

- Full-Text Search
- Semantic Search through Local Embeddings
- Conversation Clustering through Local Embeddings
- Tagging through Cloud LLMs (OpenRouter)
- Multi-Conversation Summaries though Cloud LLMs to use anywhere (see [summary_example.txt](summary_example.txt))

Check out the [video demo](https://www.youtube.com/watch?v=4ujYZeF3SNQ) to see all of this in action! I have no clue if this will be useful to anyone else, but I've been using this basically every day to find old Claude conversations and combine them into new ones. And I really feel like this is how the Claude and ChatGPT web apps should have been designed in the first place, if ChatGPT didn't come out as a premature research demo, which then set the standard for every other chat app to follow.

## Warnings

`Alibaba-NLP/gte-multilingual-base` is the local embedding model that is used for embedding generation, which does require a competent GPU to run. It also relies on some amount of remote code, instead of being fully local, which is why turned on `trust_remote_code`  in the SentenceTransformer Python module. Definitely be aware of that before running the code!

Additionally, as I eluded to earlier, `openai/gpt-oss-120b` is being used on Groq through OpenRouter to scan the conversations for tag generation. So definitely be aware of the privacy implications of that, and also the fact that it requires an API key which is being used inside a loop. I generated tags from around 3000 conversations with 20,000 messages in around half an hour with about a dollar of credit spend, but once again make sure you know what you are doing!

## Usage

Since this is just a small personal project, I did not decide to go through the effort of bundling the Python Flask entire app into a single user-friendly executable, so you should be somewhat comfortable with code to run this:

```bash
git clone https://github.com/conversation-explorer/conversation-explorer.git
cd conversation-explorer
uv pip install -e .
```

Go to https://claude.ai/settings/data-privacy-controls and click "Export data"

Download the archive, and extract `conversations.json` to `conversation-explorer/data`

If you want to use the cloud LLM features of tagging and summarization, make a key at https://openrouter.ai/settings/keys, create the `.env` file in the project directory, and put your key into the file like this: `OR_KEY=sk-or-v1-abc123`.
The actual tags that are available to the LLM are pre-determined and defined inside "system_prompt.py", but you probably want to tailor them to your own conversations. I recommend you do this by extracting conversation titles with a command like 
```bash
jq -r '.[] | .name' data/conversations.json | grep -v '^$' > conversation_titles.txt
```
and giving them to Claude Sonnet or Opus. I always tell it to generate between 100-200 tags.

Now you are ready to process the conversations with `uv run build.py`

And finally run the app on localhost with `uv run app.py`

## Future Plans

Ideally, I wanted to keep the backend either fully offline or fully in the cloud. The problem with fully in the cloud was that hosted embedding models from OpenAI or Google are really annoying with input size and rate limits, and unfortunately a far cry from the "just works" experience that OpenRouter delivers. On the other hand, the problem with fully offline was that local LLMs would always seem to have memory leaks when running on llama.cpp (Ollama and LM Studio) when processing a large number of documents, no matter what I tried to isolate sessions. So I felt like I had to go on this awkward middle-ground with the best of both worlds to get this project done in a reasonable amount of time. Let me know if you know of any solutions to these problems!

It's also worth mentioning that there might have been some vibe coding involved in the Flask part of the app, so be aware that the codebase is not the cleanest thing in the world. The whole project is still only 3500 lines in total though, so if you want new features, you should be able to relatively easily patch them in yourself with coding agents. Suggestions, comments, pull requests, forks, or new projects from the ground up addressing any of the above problems are very welcome!

The next step would basically be making a full on chat client that has all these features built-in, so you don't need to manually export from Claude all the time. But for now, I think this is a good solution, because I have not seen anyone else building LLM memory apps that actually let you extract from existing conversations in this way. I hope it can be useful to someone out there!

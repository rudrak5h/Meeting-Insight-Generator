# AI-Powered Meeting Insight Generator

This application converts meeting audio or transcript into structured insights including:

- Meeting Summary
- Key Discussion Points
- Decisions Made
- Action Items

## Tech Stack
- Speech-to-Text: OpenAI Whisper
- NLP Model: facebook/bart-large-cnn
- Backend & Frontend: Streamlit
- Deployment: Streamlit Cloud

## How It Works
1. Upload audio or paste transcript
2. Audio converted to text using Whisper
3. Transcript summarized using BART
4. Rule-based extraction identifies decisions and action items
5. Structured insights displayed and downloadable

## Example Input
Council meeting transcript or MP3 file.

## Output
Structured meeting insights ready for review.


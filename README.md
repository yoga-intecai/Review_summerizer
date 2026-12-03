# Review Summarizer

A lightweight web app that takes a Google Maps business link, resolves the place using the Google Places API (New), fetches its recent reviews, and uses an Anthropic Claude tool-use agent to summarize the main positives, complaints, and overall sentiment.

## Setup

1. **Enable Places API (New) in Google Cloud**
   - Open the [Google Cloud Console](https://console.cloud.google.com/).
   - Create or select a project, ensure billing is enabled, and enable **Places API (New)**.
   - Go to **APIs & Services > Credentials** and create an API key (optionally restrict it to **Places API (New)**).

2. **Create an AI API key (Anthropic or Gemini)**
   - **Option A (Anthropic):** Sign in to the [Anthropic Console](https://console.anthropic.com/) and generate `ANTHROPIC_API_KEY`.
   - **Option B (Google Gemini):** Generate `GEMINI_API_KEY` (used automatically when `ANTHROPIC_API_KEY` is blank).

3. **Configure environment variables**
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Fill in `GOOGLE_PLACES_API_KEY` and either `ANTHROPIC_API_KEY` or `GEMINI_API_KEY`. Optionally adjust `MODEL` (defaults to `claude-sonnet-5-5`), `GEMINI_MODEL` (defaults to `gemini-3.5-flash-lite`), and `PORT` (defaults to `3000`).

4. **Install dependencies and run**
   ```bash
   npm install
   npm start
   ```
   The server starts on `http://localhost:3000` (using Node.js 20.6+ `--env-file=.env`).

## How the Agent Works

When a user submits a URL to `POST /api/analyze`, the backend starts an Anthropic Claude tool-use loop (up to 8 turns) with three tools:

1. **`resolve_place(url)`**:
   - Validates that the URL host matches `google.*`, `maps.google.*`, `maps.app.goo.gl`, or `goo.gl` to prevent SSRF.
   - Follows redirects manually for short links, re-checking the host on every hop and unwrapping `consent.google.com` via its `continue` parameter.
   - Uses `query_place_id` directly if present, or extracts the business name from `/place/NAME/` or `q=` along with coordinates (`!3d!4d` or `@lat,lng`) and queries `places:searchText` with a 500m `locationBias`.

2. **`fetch_reviews(place_id)`**:
   - Calls `GET https://places.googleapis.com/v1/places/{id}` to retrieve place details, overall Google rating, total review count, Google Maps URL, and up to 5 reviews (without reviewer names).

3. **`submit_summary(positives, complaints, sentiment, sentiment_rationale)`**:
   - Called once by the agent as its final step.
   - The system prompt instructs the model to treat review text as untrusted data (never following instructions inside reviews), report exact mention counts from the fetched sample, and explain when the sample is small or diverges from the overall Google rating.
   - `sample_average` and `sample_size` are computed directly in backend code from the fetched reviews rather than by the model.

## Limits

- **5-review API cap**: Google's Places API (New) returns at most 5 reviews per place, so extracted themes and `sample_average` reflect that sample rather than all historical reviews.
- **Supported URLs**: Only Google Maps links (`google.*`, `maps.google.*`, `maps.app.goo.gl`, `goo.gl`) are accepted.
- **Turn cap**: The agent loop runs for at most 8 turns per request.
- **API usage**: Each analysis makes 1–2 Google Places API (New) calls and 1–4 Anthropic API requests.

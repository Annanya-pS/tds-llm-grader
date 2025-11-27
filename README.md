---
title: "TDS LLM Grader"
emoji: "🎓"
colorFrom: "blue"
colorTo: "green"
sdk: "docker"
sdk_version: "2"
app_file: app.py
pinned: false
---
# TDS LLM Grader AIPipe Starter

A production-ready LLM-based grading system with prompt injection defenses, fallback handling, and human-in-the-loop review capabilities.

## Features

- **Secure LLM Integration**: AIPipe gateway with API key management
- **Robust Parsing**: JSON validation with retry logic and fallback models
- **Human Review**: Automatic flagging of unparseable responses
- **Evaluation Framework**: MAE, accuracy within ±1, and ECE metrics
- **Dual Interface**: FastAPI backend + Gradio UI for students and instructors
- **Deployment Ready**: Docker support and Hugging Face Spaces configuration

## Quick Start (Local Development)

### Prerequisites

- Python 3.10+
- AIPipe API key

### Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd tds-llm-grader-aipipe-starter
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment:
```bash
cp .env.example .env
# Edit .env and add your AIPIPE_API_KEY
```

### Running Tests
```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=server --cov-report=html
```

### Running Locally

**Option 1: FastAPI Server Only**
```bash
python -m uvicorn server.main:app --reload --host 0.0.0.0 --port 8000
```

**Option 2: Gradio UI (includes FastAPI backend)**
```bash
python app.py
```
Open browser to `http://localhost:7860`

### Running Evaluation
```bash
python eval/run_eval.py
```
Results saved to `eval/report_<timestamp>.json`

## Deployment to Hugging Face Spaces

### Step 1: Create a Space

1. Go to https://huggingface.co/spaces
2. Click "Create new Space"
3. Choose "Gradio" as the SDK
4. Name your space (e.g., `tds-llm-grader`)

### Step 2: Configure Secrets

**CRITICAL**: Do NOT commit your `AIPIPE_API_KEY` to the repository!

1. In your Space settings, go to "Repository secrets"
2. Add secret: `AIPIPE_API_KEY` = `<your-key>`
3. (Optional) Add: `AIPIPE_BASE_URL` if using custom endpoint

### Step 3: Push Code
```bash
# Add HF remote
git remote add hf https://huggingface.co/spaces/<your-username>/<space-name>

# Push to HF
git push hf main
```

Your Space will automatically build and deploy!

## API Endpoints

- `POST /grade` - Grade a student submission
- `POST /override` - Instructor overrides a grade
- `GET /results/{student_id}` - Retrieve student's grading history
- `GET /question/{question_id}` - Get all submissions for a question

## Security Notes

⚠️ **IMPORTANT SECURITY PRACTICES**:

1. **Never commit API keys**: Use environment variables or HF Spaces secrets
2. **Secret redaction**: Raw LLM responses are logged with automatic secret redaction
3. **Prompt injection defense**: System prompt enforces strict refusal policy
4. **Input validation**: All requests validated via Pydantic schemas

## Configuration

Edit `config.yaml` to customize:
- Model preferences and fallbacks
- Retry limits and timeouts
- Temperature and sampling parameters
- Logging verbosity

## Project Structure
```
server/
  ├── aipipe_client.py   # AIPipe HTTP client
  ├── schemas.py         # Pydantic models
  ├── grader.py          # Core grading logic with retry/fallback
  ├── db.py              # SQLite operations
  └── main.py            # FastAPI application

prompts/
  ├── grader_system.txt  # System prompt with security policy
  └── grader_template.txt # Few-shot grading template

tests/
  └── test_grader.py     # Unit tests with mocked responses

eval/
  └── run_eval.py        # Evaluation metrics (MAE, ECE)
```

## Customization Guide

### Adapting for Different LLM Providers

If AIPipe's schema differs from the assumed format, edit these locations:

1. **`server/aipipe_client.py`**: 
   - Update request payload structure in `call_aipipe()`
   - Modify response parsing logic
   - Adjust error handling for provider-specific error codes

2. **`config.yaml`**:
   - Change model hints to match provider naming
   - Update fallback models list

3. **Environment variables**:
   - Add provider-specific configuration to `.env`

### Adding New Evaluation Metrics

1. Edit `eval/run_eval.py`
2. Implement metric function
3. Add to results dictionary

## Known Issues & Limitations

- SQLite used for simplicity (consider PostgreSQL for production)
- No authentication/authorization implemented
- Rate limiting not included
- Concurrent request handling uses default uvicorn workers
- ECE calculation requires calibration set tuning

## License

MIT License - See LICENSE file for details

## Support

For issues or questions, open a GitHub issue or contact the maintainers.
```


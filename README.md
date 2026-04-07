# OpenEnv Fraud Detection Environment

A production-ready OpenEnv environment for agent-based financial fraud detection.

## Environment Description

This environment exposes a FastAPI server that models real-world transaction risk assessment. Agents receive order observations and may:

- `analyze_order`
- `flag_fraud`
- `approve_order`
- `reject_order`
- `request_more_info`

The system returns structured JSON for each state.

## State Structure

Each observation contains:

- `order_id` (int)
- `amount` (float)
- `user_history` (list of floats)
- `risk_score` (float)
- `status` (pending / approved / rejected)
- `flags` (list of strings)
- `difficulty` (easy / medium / hard)
- `step_count` (int)
- `analyzed` (bool)
- `flagged` (bool)
- `request_more_info` (bool)

## Action Space

- `analyze_order`
- `flag_fraud`
- `approve_order`
- `reject_order`
- `request_more_info`

## Reward Logic

The environment uses partial rewards with normalization:

- +0.2 for `analyze_order`
- +0.3 for correctly `flag_fraud`
- +0.5 for correct `approve_order` / `reject_order`
- -0.5 for incorrect `approve_order` / `reject_order`

The returned `reward` value is normalized to the `[0.0, 1.0]` range. The raw reward is preserved in `raw_reward`.

## Difficulty Levels

- `easy`: classify fraud vs normal
- `medium`: assign risk and flag fraud
- `hard`: full workflow with analysis and decision-making

Each task returns a normalized score between `0.0` and `1.0` in the `scores` field.

## API Endpoints

- `POST /reset` - initialize the environment and return the first observation
- `POST /step` - submit an action and receive the updated observation, reward, done flag, and task scores
- `GET /state` - retrieve the current observation

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the server:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

Example reset request:

```bash
curl -X POST "http://localhost:7860/reset" -H "Content-Type: application/json" -d '{"difficulty":"hard"}'
```

Example step request:

```bash
curl -X POST "http://localhost:7860/step" -H "Content-Type: application/json" -d '{"action":"analyze_order"}'
```

## Docker

Build the image:

```bash
docker build -t fraud-openenv .
```

Run the container:

```bash
docker run -p 7860:7860 fraud-openenv
```

The server will be available at `http://localhost:7860`.

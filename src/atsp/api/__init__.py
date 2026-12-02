"""REST API for the web app: a thin FastAPI layer over the existing solvers.

The algorithms themselves live in atsp.bruteforce, atsp.qaoa and atsp.grover; this package
only validates requests, calls them, and shapes their results as JSON. Run with

    python -m atsp.api            (or: uvicorn atsp.api.app:create_app --factory)

See docs/web_app.md for endpoints and environment variables.
"""

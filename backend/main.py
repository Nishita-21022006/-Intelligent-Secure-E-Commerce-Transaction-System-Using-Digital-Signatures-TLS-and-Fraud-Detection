"""
main.py
FastAPI application entry point. Wires together CORS, rate limiting,
and all route modules.
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from routes.auth_routes import router as auth_router
from routes.product_routes import router as product_router
from routes.transaction_routes import router as transaction_router

from rate_limiter import limiter

app = FastAPI(title="Intelligent Secure E-Commerce Transaction System")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500", "http://127.0.0.1:5500"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


app.include_router(auth_router)
app.include_router(product_router)
app.include_router(transaction_router)
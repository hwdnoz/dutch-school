.PHONY: help install-backend install-frontend install-eval install dev backend frontend eval ollama clean

help:
	@echo "Dutch Language Learning - Makefile Commands"
	@echo ""
	@echo "Setup:"
	@echo "  make install          - Install both backend and frontend dependencies"
	@echo "  make install-backend  - Install Python backend dependencies"
	@echo "  make install-frontend - Install Node.js frontend dependencies"
	@echo "  make install-eval     - Install evaluation dependencies"
	@echo ""
	@echo "Development:"
	@echo "  make dev              - Start both backend and frontend (recommended)"
	@echo "  make backend          - Start backend server only"
	@echo "  make frontend         - Start frontend dev server only"
	@echo ""
	@echo "Services:"
	@echo "  make ollama           - Start ollama service"
	@echo ""
	@echo "Testing:"
	@echo "  make eval             - Run model evaluation tests (backend must be running)"
	@echo ""
	@echo "Cleanup:"
	@echo "  make clean            - Remove node_modules, venv, and cache files"

install: install-backend install-frontend
	@echo "✓ All dependencies installed!"

install-backend:
	@echo "Installing backend dependencies..."
	@cd backend && python3 -m venv venv
	@cd backend && . venv/bin/activate && pip install -r requirements.txt
	@echo "✓ Backend dependencies installed"

install-frontend:
	@echo "Installing frontend dependencies..."
	@cd frontend && npm install
	@echo "✓ Frontend dependencies installed"

install-eval:
	@echo "Installing evaluation dependencies..."
	@cd evaluations && python3 -m venv venv
	@cd evaluations && . venv/bin/activate && pip install -r requirements.txt
	@echo "✓ Evaluation dependencies installed"

dev:
	@echo "Starting Dutch Language Learning App..."
	@echo "Backend: http://localhost:8000"
	@echo "Frontend: http://localhost:5173"
	@echo "API Docs: http://localhost:8000/docs"
	@echo ""
	@echo "Press Ctrl+C to stop both servers"
	@echo ""
	@make -j2 backend frontend

backend:
	@echo "Starting backend server..."
	@cd backend && . venv/bin/activate && python api.py

frontend:
	@echo "Starting frontend dev server..."
	@cd frontend && npm run dev

eval:
	@echo "Running model evaluation..."
	@echo ""
	@if [ ! -d "evaluations/venv" ]; then \
		echo "❌ Error: Evaluation dependencies not installed!"; \
		echo ""; \
		echo "Please install evaluation dependencies first:"; \
		echo "  make install-eval"; \
		exit 1; \
	fi
	@if ! curl -s http://localhost:8000/health > /dev/null 2>&1; then \
		echo "❌ Error: Backend is not running!"; \
		echo ""; \
		echo "Please start the backend first:"; \
		echo "  make backend"; \
		echo ""; \
		echo "Then run evaluation in another terminal:"; \
		echo "  make eval"; \
		exit 1; \
	fi
	@cd evaluations && . venv/bin/activate && python eval.py

ollama:
	@echo "Starting ollama service..."
	@ollama serve

clean:
	@echo "Cleaning up..."
	@rm -rf frontend/node_modules
	@rm -rf backend/venv
	@rm -rf backend/__pycache__
	@rm -rf evaluations/venv
	@rm -rf evaluations/__pycache__
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete
	@echo "✓ Cleanup complete"

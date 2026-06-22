.PHONY: build build-bot build-runtime up down logs

build: build-bot build-runtime

build-bot:
	docker build -t capture/recato-bot:local ./services/recato-bot

build-runtime:
	docker build -t capture/runtime-api:local ./services/runtime-api

up:
	docker compose up -d

down:
	docker compose down

logs:
	docker compose logs -f

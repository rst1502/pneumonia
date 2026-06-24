# ── Frontend: build React app, serve with nginx ─────────────────────────────
FROM node:20-slim AS build

WORKDIR /app
COPY package.json ./
RUN npm install

COPY . .

# Backend URL injected at build time (overridable via docker-compose build args)
ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL

RUN npm run build

FROM nginx:1.27-alpine

COPY --from=build /app/dist /usr/share/nginx/html
COPY nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://localhost:80/ || exit 1

CMD ["nginx", "-g", "daemon off;"]

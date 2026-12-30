-- OmniMemory Schema for PostgreSQL
CREATE TABLE IF NOT EXISTS projects (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) UNIQUE NOT NULL,
    root_path VARCHAR(512),
    blueprint TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sessions (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(128) UNIQUE NOT NULL,
    project_name VARCHAR(255) REFERENCES projects(name) ON DELETE CASCADE,
    client_type VARCHAR(64),
    started_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_active TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id SERIAL PRIMARY KEY,
    project_name VARCHAR(255) NOT NULL,
    session_id VARCHAR(128),
    current_status TEXT NOT NULL,
    where_we_left_off TEXT NOT NULL,
    last_file_touched VARCHAR(512),
    next_tasks TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS chat_events (
    id SERIAL PRIMARY KEY,
    project_name VARCHAR(255) NOT NULL,
    session_id VARCHAR(128),
    role VARCHAR(32) NOT NULL,
    content TEXT NOT NULL,
    tool_name VARCHAR(128),
    tool_input JSONB,
    tool_output TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_chat_events_project ON chat_events(project_name);
CREATE INDEX IF NOT EXISTS idx_checkpoints_project ON checkpoints(project_name);
CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_name);

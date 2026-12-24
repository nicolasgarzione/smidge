CREATE TABLE IF NOT EXISTS players (key TEXT PRIMARY KEY, name TEXT NOT NULL, token TEXT NOT NULL, created INTEGER NOT NULL);
-- One row per player per day: their best turn. drawings lets a suspicious score be checked against the model later.
CREATE TABLE IF NOT EXISTS turns (key TEXT NOT NULL, day TEXT NOT NULL, model TEXT NOT NULL, total INTEGER NOT NULL,
  results TEXT NOT NULL, drawings TEXT NOT NULL, created INTEGER NOT NULL, PRIMARY KEY (key, day, model));
CREATE INDEX IF NOT EXISTS by_day ON turns (model, day, total DESC);
CREATE INDEX IF NOT EXISTS by_total ON turns (model, total DESC);

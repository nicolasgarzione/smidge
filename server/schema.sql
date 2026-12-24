CREATE TABLE IF NOT EXISTS players (key TEXT PRIMARY KEY, name TEXT NOT NULL, token TEXT NOT NULL, created INTEGER NOT NULL);
-- One row per player per day: their best turn. drawings lets a suspicious score be checked against the model later.
CREATE TABLE IF NOT EXISTS turns (key TEXT NOT NULL, day TEXT NOT NULL, model TEXT NOT NULL, total INTEGER NOT NULL,
  results TEXT NOT NULL, drawings TEXT NOT NULL, created INTEGER NOT NULL, PRIMARY KEY (key, day, model));
CREATE INDEX IF NOT EXISTS by_day ON turns (model, day, total DESC);
CREATE INDEX IF NOT EXISTS by_total ON turns (model, total DESC);
-- Each player's best turn per model, so the all-time board reads 50 rows however long the game runs.
CREATE TABLE IF NOT EXISTS bests (model TEXT NOT NULL, key TEXT NOT NULL, day TEXT NOT NULL, total INTEGER NOT NULL,
  results TEXT NOT NULL, created INTEGER NOT NULL, PRIMARY KEY (model, key));
CREATE INDEX IF NOT EXISTS by_best ON bests (model, total DESC, created);
INSERT INTO bests (model, key, day, total, results, created)
  SELECT model, key, day, MAX(total), results, created FROM turns WHERE true GROUP BY model, key ON CONFLICT DO NOTHING;

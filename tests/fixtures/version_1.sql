-- A version 1 database with two people, written by commit 829fb48.
CREATE TABLE config (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE TABLE peers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                peer_type TEXT NOT NULL DEFAULT 'user',
                static_profile TEXT,
                profile_updated_at TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );
CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                started_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                ended_at TEXT,
                summary TEXT,
                metadata TEXT NOT NULL DEFAULT '{}'
            );
CREATE TABLE messages (
                id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL REFERENCES sessions(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );
CREATE TABLE notes (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                source_message_id TEXT REFERENCES messages(id),
                content TEXT NOT NULL,
                context_description TEXT,
                keywords TEXT NOT NULL DEFAULT '[]',
                tags TEXT NOT NULL DEFAULT '[]',
                note_type TEXT NOT NULL DEFAULT 'observation',
                provenance TEXT NOT NULL DEFAULT 'organic',
                durability TEXT NOT NULL DEFAULT 'contextual',
                emotional_weight REAL NOT NULL DEFAULT 0.5,
                importance REAL NOT NULL DEFAULT 0.0,
                confidence REAL NOT NULL DEFAULT 0.8,
                evidence_count INTEGER NOT NULL DEFAULT 1,
                unique_sessions_mentioned INTEGER NOT NULL DEFAULT 1,
                q_value REAL NOT NULL DEFAULT 0.0,
                access_count INTEGER NOT NULL DEFAULT 0,
                last_accessed_at TEXT,
                times_surfaced INTEGER NOT NULL DEFAULT 0,
                decay_score REAL NOT NULL DEFAULT 1.0,
                is_buffered INTEGER NOT NULL DEFAULT 1,
                canonical_note_id TEXT,
                is_invalidated INTEGER NOT NULL DEFAULT 0,
                invalidated_by TEXT,
                correction_of TEXT,
                dreamed_at TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                zvec_id TEXT
            );
CREATE TABLE links (
                id TEXT PRIMARY KEY,
                source_note_id TEXT NOT NULL REFERENCES notes(id),
                target_note_id TEXT NOT NULL REFERENCES notes(id),
                link_type TEXT NOT NULL,
                strength REAL NOT NULL DEFAULT 0.5,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}',
                UNIQUE(source_note_id, target_note_id, link_type)
            );
CREATE TABLE task_queue (
                id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                priority INTEGER NOT NULL DEFAULT 0,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                error TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                started_at TEXT,
                completed_at TEXT,
                next_attempt_at TEXT
            );
CREATE TABLE peer_profiles (
                peer_id TEXT PRIMARY KEY REFERENCES peers(id),
                sections TEXT NOT NULL DEFAULT '{}',
                fact_count INTEGER NOT NULL DEFAULT 0,
                generated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                source_note_ids TEXT NOT NULL DEFAULT '[]'
            );
CREATE TABLE entity_mentions (
                id TEXT PRIMARY KEY,
                note_id TEXT NOT NULL REFERENCES notes(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                entity_name TEXT NOT NULL,
                entity_type TEXT NOT NULL DEFAULT 'other',
                mention_context TEXT,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE TABLE colbert_tokens (
                note_id TEXT PRIMARY KEY REFERENCES notes(id),
                token_embeddings BLOB NOT NULL,
                num_tokens INTEGER NOT NULL,
                created_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE TABLE feedback_events (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                note_ids TEXT NOT NULL DEFAULT '[]',
                feedback_type TEXT NOT NULL,
                correction_text TEXT,
                query TEXT,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE TABLE agent_topic_tracker (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                topic_cluster TEXT NOT NULL,
                consecutive_agent_sessions INTEGER NOT NULL DEFAULT 0,
                last_organic_session_id TEXT,
                last_seen_session_id TEXT,
                flagged_for_decay INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE VIRTUAL TABLE notes_fts USING fts5(
                content, context_description, keywords, tags,
                content='notes', content_rowid='rowid'
            );
CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
                INSERT INTO notes_fts(rowid, content, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.context_description, new.keywords, new.tags);
            END;
CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.context_description, old.keywords, old.tags);
            END;
CREATE TRIGGER notes_au AFTER UPDATE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.context_description, old.keywords, old.tags);
                INSERT INTO notes_fts(rowid, content, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.context_description, new.keywords, new.tags);
            END;
CREATE INDEX idx_sessions_peer_id ON sessions(peer_id);
CREATE INDEX idx_sessions_started_at ON sessions(started_at);
CREATE INDEX idx_messages_session_id ON messages(session_id);
CREATE INDEX idx_messages_created_at ON messages(created_at);
CREATE INDEX idx_notes_peer_id ON notes(peer_id);
CREATE INDEX idx_notes_session_id ON notes(session_id);
CREATE INDEX idx_notes_note_type ON notes(note_type);
CREATE INDEX idx_notes_durability ON notes(durability);
CREATE INDEX idx_notes_is_buffered ON notes(is_buffered);
CREATE INDEX idx_notes_decay_score ON notes(decay_score);
CREATE INDEX idx_notes_importance ON notes(importance);
CREATE INDEX idx_notes_created_at ON notes(created_at);
CREATE INDEX idx_links_source ON links(source_note_id);
CREATE INDEX idx_links_target ON links(target_note_id);
CREATE INDEX idx_links_type ON links(link_type);
CREATE INDEX idx_task_queue_status_priority ON task_queue(status, priority DESC);
CREATE INDEX idx_entity_mentions_peer_id ON entity_mentions(peer_id);
CREATE INDEX idx_entity_mentions_entity_name ON entity_mentions(entity_name);
CREATE INDEX idx_entity_mentions_note_id ON entity_mentions(note_id);
CREATE INDEX idx_notes_is_invalidated ON notes(is_invalidated);
CREATE INDEX idx_notes_q_value ON notes(q_value);
CREATE INDEX idx_feedback_events_peer_id ON feedback_events(peer_id);
CREATE INDEX idx_feedback_events_session_id ON feedback_events(session_id);
CREATE INDEX idx_agent_topic_tracker_peer_id ON agent_topic_tracker(peer_id);
INSERT INTO config VALUES ('schema_version', '1', '2026-12-25T21:54:00.677Z');
INSERT INTO peers VALUES ('01MAQK4QA39DQK6M1XR7T71D8G', 'me', 'user', NULL, NULL, '2026-12-25T21:54:03.203Z', '{}');
INSERT INTO peers VALUES ('01MAQK4RQ4DG8PWPST3M54Y9B5', 'someone else', 'user', NULL, NULL, '2026-12-25T21:54:04.644Z', '{}');
INSERT INTO sessions VALUES ('01MAQK4QA39DQK6M1XR7T71D8H', '01MAQK4QA39DQK6M1XR7T71D8G', '2026-12-25T21:54:03.203Z', NULL, NULL, '{}');
INSERT INTO sessions VALUES ('01MAQK4QA482S44JY0HSK3MY60', '01MAQK4QA39DQK6M1XR7T71D8G', '2026-12-25T21:54:03.204Z', NULL, NULL, '{}');
INSERT INTO sessions VALUES ('01MAQK4QA482S44JY0HSK3MY61', '01MAQK4QA39DQK6M1XR7T71D8G', '2026-12-25T21:54:03.204Z', NULL, NULL, '{}');
INSERT INTO messages VALUES ('01MAQK4QA482S44JY0HSK3MY62', '01MAQK4QA39DQK6M1XR7T71D8H', '01MAQK4QA39DQK6M1XR7T71D8G', 'user', 'My rent is $900 a month', '2026-12-25T21:54:03.204Z', '{}');
INSERT INTO notes VALUES ('01MAQK4QB7C220Z4E916B9W7Q2', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'My rent is $900 a month', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.40367271172731284, 0.8, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, '01MAQK4RM4H8H05GJ9VYWVVZ70', 0, NULL, NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:03.240Z', '2026-12-25T21:54:05.322202Z', '01MAQK4QB7C220Z4E916B9W7Q2');
INSERT INTO notes VALUES ('01MAQK4QVW5GGRNZNTAPJG3J42', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'My sister is a vet', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.40367271172731284, 0.8, 3, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:03.776Z', '2026-12-25T21:54:05.322202Z', '01MAQK4QVW5GGRNZNTAPJG3J42');
INSERT INTO notes VALUES ('01MAQK4QXWN5VS4NWXQRRS5S86', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'I live in Berlin', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.35571680942997686, 0.3, 1, 1, -0.05, 0, NULL, 0, 1.0, 0, NULL, 1, '01MAQK4S0APQKYR97GPNBX6SVA', NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:03.836Z', '2026-12-25T21:54:04.995374Z', '01MAQK4QXWN5VS4NWXQRRS5S86');
INSERT INTO notes VALUES ('01MAQK4R040XBWKH9VQK19VHSX', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'I love hiking in the mountains', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.35571680942997686, 0.8, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:03.912Z', '2026-12-25T21:54:05.322202Z', '01MAQK4R040XBWKH9VQK19VHSX');
INSERT INTO notes VALUES ('01MAQK4R2GK3X0ZTFNGBJMAMM2', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'I use C# at work', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.35571680942997686, 0.8, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:03.985Z', '2026-12-25T21:54:05.322202Z', '01MAQK4R2GK3X0ZTFNGBJMAMM2');
INSERT INTO notes VALUES ('01MAQK4R4P3QX8WCFDAGNBZ0ZW', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA39DQK6M1XR7T71D8H', NULL, 'Peanuts make me ill', NULL, '[]', '[]', 'observation', 'organic', 'permanent', 0.5, 0.40367271172731284, 0.3, 2, 1, -0.05, 0, NULL, 0, 1.0, 0, NULL, 1, '01MAQK4S23XF8G1934FYRYKA09', NULL, '2026-12-25T21:54:04.191875Z', '2026-12-25T21:54:04.056Z', '2026-12-25T21:54:05.062935Z', '01MAQK4R4P3QX8WCFDAGNBZ0ZW');
INSERT INTO notes VALUES ('01MAQK4R9NARTA2APCVMWZRD5A', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY60', NULL, 'My rent is $1400 a month', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.44494873935129065, 0.8, 2, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, '01MAQK4RM4H8H05GJ9VYWVVZ70', 0, NULL, NULL, NULL, '2026-12-25T21:54:04.213Z', '2026-12-25T21:54:05.322202Z', '01MAQK4R9NARTA2APCVMWZRD5A');
INSERT INTO notes VALUES ('01MAQK4RBF3QQXX3KP40KQCK8Z', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY60', NULL, 'My brother is a vet', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.40367271172731284, 0.8, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, '01MAQK4QVW5GGRNZNTAPJG3J42', 0, NULL, NULL, NULL, '2026-12-25T21:54:04.271Z', '2026-12-25T21:54:05.322202Z', '01MAQK4RBF3QQXX3KP40KQCK8Z');
INSERT INTO notes VALUES ('01MAQK4RDCG9QZXVSAG686ZSHJ', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY60', NULL, 'my sister is a vet.', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.40367271172731284, 0.8, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, '01MAQK4QVW5GGRNZNTAPJG3J42', 0, NULL, NULL, NULL, '2026-12-25T21:54:04.333Z', '2026-12-25T21:54:05.322202Z', '01MAQK4RDCG9QZXVSAG686ZSHJ');
INSERT INTO notes VALUES ('01MAQK4RFPA2RN0ZRP1W1BYVFV', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY60', NULL, 'Peanuts make me ill', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.40367271172731284, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, '01MAQK4R4P3QX8WCFDAGNBZ0ZW', 0, NULL, NULL, NULL, '2026-12-25T21:54:04.406Z', '2026-12-25T21:54:04.528543Z', '01MAQK4RFPA2RN0ZRP1W1BYVFV');
INSERT INTO notes VALUES ('01MAQK4RM4H8H05GJ9VYWVVZ70', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY61', NULL, 'My rent is $1600 a month', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.44494873935129065, 0.8, 3, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 0, NULL, 0, NULL, NULL, NULL, '2026-12-25T21:54:04.548Z', '2026-12-25T21:54:05.322202Z', '01MAQK4RM4H8H05GJ9VYWVVZ70');
INSERT INTO notes VALUES ('01MAQK4RQQARGRQN0CRVPWM3RX', '01MAQK4RQ4DG8PWPST3M54Y9B5', NULL, NULL, 'I live in Berlin', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.35571680942997686, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, NULL, '2026-12-25T21:54:04.663Z', '2026-12-25T21:54:04.872323Z', '01MAQK4RQQARGRQN0CRVPWM3RX');
INSERT INTO notes VALUES ('01MAQK4RSQPMFZYWRQ8K3MD0GC', '01MAQK4RQ4DG8PWPST3M54Y9B5', NULL, NULL, 'I play the cello', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.35571680942997686, 0.8, 2, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, NULL, '2026-12-25T21:54:04.727Z', '2026-12-25T21:54:04.873198Z', '01MAQK4RSQPMFZYWRQ8K3MD0GC');
INSERT INTO notes VALUES ('01MAQK4RVRV0G87WC4FW6VB4HS', '01MAQK4RQ4DG8PWPST3M54Y9B5', NULL, NULL, 'I play the cello', NULL, '[]', '[]', 'observation', 'organic', 'contextual', 0.5, 0.35571680942997686, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, '01MAQK4RSQPMFZYWRQ8K3MD0GC', 0, NULL, NULL, NULL, '2026-12-25T21:54:04.792Z', '2026-12-25T21:54:04.873369Z', '01MAQK4RVRV0G87WC4FW6VB4HS');
INSERT INTO notes VALUES ('01MAQK4RY9PNPFV7BV86SSPPKZ', '01MAQK4QA39DQK6M1XR7T71D8G', NULL, NULL, 'The user spends weekends outdoors near Berlin', NULL, '[]', '[]', 'inference', 'inferred', 'contextual', 0.5, 0.35571680942997686, 0.6, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, NULL, '2026-12-25T21:54:04.873Z', '2026-12-25T21:54:04.873Z', NULL);
INSERT INTO notes VALUES ('01MAQK4S0APQKYR97GPNBX6SVA', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY61', NULL, 'I live in Munich', NULL, '[]', '[]', 'observation', 'user_confirmed', 'permanent', 0.5, 0.35571680942997686, 1.0, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 1, NULL, 0, NULL, '01MAQK4QXWN5VS4NWXQRRS5S86', NULL, '2026-12-25T21:54:04.938Z', '2026-12-25T21:54:05.322202Z', '01MAQK4S0APQKYR97GPNBX6SVA');
INSERT INTO notes VALUES ('01MAQK4S23XF8G1934FYRYKA09', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY61', NULL, 'Walnuts make me ill', NULL, '[]', '[]', 'observation', 'user_confirmed', 'permanent', 0.5, 0.40367271172731284, 1.0, 1, 1, 0.0, 1, '2026-12-25T21:54:05.322202Z', 1, 1.0, 1, NULL, 0, NULL, '01MAQK4R4P3QX8WCFDAGNBZ0ZW', NULL, '2026-12-25T21:54:04.995Z', '2026-12-25T21:54:05.322202Z', '01MAQK4S23XF8G1934FYRYKA09');
INSERT INTO links VALUES ('01MAQK4S093FE33BC30S6A6669', '01MAQK4RY9PNPFV7BV86SSPPKZ', '01MAQK4QXWN5VS4NWXQRRS5S86', 'derived_from', 0.5, '2026-12-25T21:54:04.937Z', '{}');
INSERT INTO links VALUES ('01MAQK4S0APQKYR97GPNBX6SV7', '01MAQK4RY9PNPFV7BV86SSPPKZ', '01MAQK4R040XBWKH9VQK19VHSX', 'derived_from', 0.5, '2026-12-25T21:54:04.938Z', '{}');
INSERT INTO links VALUES ('01MAQK4S0APQKYR97GPNBX6SV8', '01MAQK4R2GK3X0ZTFNGBJMAMM2', '01MAQK4QXWN5VS4NWXQRRS5S86', 'derived_from', 0.5, '2026-12-25T21:54:04.938Z', '{}');
INSERT INTO links VALUES ('01MAQK4S0APQKYR97GPNBX6SV9', '01MAQK4R2GK3X0ZTFNGBJMAMM2', '01MAQK4RFPA2RN0ZRP1W1BYVFV', 'semantic', 0.5, '2026-12-25T21:54:04.938Z', '{}');
INSERT INTO task_queue VALUES ('01MAQK4SCAF4KT5S2JN89TT6GQ', 'derive', '{"message_id": "01MAQK4QA482S44JY0HSK3MY62"}', 'pending', 0, 0, 3, NULL, '2026-12-25T21:54:05.323Z', NULL, NULL, NULL);
INSERT INTO feedback_events VALUES ('01MAQK4S23XF8G1934FYRYKA08', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY61', '["01MAQK4QXWN5VS4NWXQRRS5S86"]', 'correction', 'I live in Munich', NULL, '2026-12-25T21:54:04.995Z');
INSERT INTO feedback_events VALUES ('01MAQK4S47F0Y1SZXF0X1X41RH', '01MAQK4QA39DQK6M1XR7T71D8G', '01MAQK4QA482S44JY0HSK3MY61', '["01MAQK4R4P3QX8WCFDAGNBZ0ZW"]', 'correction', 'Walnuts make me ill', NULL, '2026-12-25T21:54:05.063Z');

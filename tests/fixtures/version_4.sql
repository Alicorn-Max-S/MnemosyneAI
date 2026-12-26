-- A version 4 database of invented data, written by commit d9f0147.
CREATE TABLE config (
                key TEXT PRIMARY KEY,
                value TEXT,
                updated_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
            );
CREATE TABLE peers (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                peer_type TEXT NOT NULL DEFAULT 'user',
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
                trust TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                metadata TEXT NOT NULL DEFAULT '{}'
            );
CREATE TABLE message_chunks (
                id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL REFERENCES messages(id),
                peer_id TEXT NOT NULL REFERENCES peers(id),
                "start" INTEGER NOT NULL,
                "end" INTEGER NOT NULL
            );
CREATE TABLE notes (
                id TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL REFERENCES peers(id),
                session_id TEXT REFERENCES sessions(id),
                source_message_id TEXT REFERENCES messages(id),
                content TEXT NOT NULL,
                source_start INTEGER,
                source_end INTEGER,
                passage_start INTEGER,
                passage_end INTEGER,
                context_message_id TEXT REFERENCES messages(id),
                context_quote TEXT,
                context_description TEXT,
                keywords TEXT NOT NULL DEFAULT '[]',
                tags TEXT NOT NULL DEFAULT '[]',
                note_type TEXT NOT NULL DEFAULT 'observation',
                provenance TEXT NOT NULL DEFAULT 'organic',
                trust TEXT NOT NULL DEFAULT 'user',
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
                event_start TEXT,
                event_end TEXT,
                event_quote TEXT,
                clear_text TEXT,
                statement_kind TEXT,
                card_section TEXT,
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
INSERT INTO config VALUES ('schema_version', '4', '2026-12-26T04:33:41.648Z');
INSERT INTO peers VALUES ('01MARA0FRHCN4BXWT1TQAR1R30', 'me', 'user', '2026-12-26T04:33:41.650Z', '{}');
INSERT INTO sessions VALUES ('01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', '2026-11-02T09:00:00.000Z', NULL, NULL, '{}');
INSERT INTO messages VALUES ('01MARA0FRKMB738AAW07B3SA2K', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', 'user', 'The roof leaks again. I''m saving for a new one.', 'user', '2026-11-02T09:01:00.000Z', '{}');
INSERT INTO messages VALUES ('01MARA0FRREPBHNGTMS4HG02KB', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', 'user', 'I live in Bergen with my sister Ana.', 'user', '2026-11-03T09:01:00.000Z', '{}');
INSERT INTO messages VALUES ('01MARA0FRW68J17TA25AS901CJ', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', 'user', 'I moved to Tromso.', 'user', '2026-12-05T09:01:00.000Z', '{}');
INSERT INTO messages VALUES ('01MARA0FS1Z2C4Q6QXZK5X7S4Z', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', 'user', 'walnuts make my throat swell', 'user', '2026-11-04T09:01:00.000Z', '{}');
INSERT INTO messages VALUES ('01MARA0FSTMB9TK58QWHQ39E5Z', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRHCN4BXWT1TQAR1R30', 'user', 'My bike is rusty', 'user', '2026-12-06T09:01:00.000Z', '{}');
INSERT INTO notes VALUES ('01MARA0FRM18PHHD6EJK2CVB4D', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRKMB738AAW07B3SA2K', 'The roof leaks again.', 0, 21, 0, 47, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 4.15716809429976852e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-02T09:01:00.000Z', '2026-12-26T04:33:41.677657Z', '01MARA0FRM18PHHD6EJK2CVB4D');
INSERT INTO notes VALUES ('01MARA0FRM18PHHD6EJK2CVB4E', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRKMB738AAW07B3SA2K', 'I''m saving for a new one.', 22, 47, 0, 47, NULL, NULL, NULL, '["roof", "savings"]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 4.15716809429976852e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', NULL, NULL, NULL, 'I''m saving for a new roof', NULL, NULL, '2026-11-02T09:01:00.000Z', '2026-12-26T04:33:41.678400Z', '01MARA0FRM18PHHD6EJK2CVB4E');
INSERT INTO notes VALUES ('01MARA0FRTRN1W1MQZA6DETZCX', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRREPBHNGTMS4HG02KB', 'I live in Bergen with my sister Ana.', 0, 36, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 4.15716809429976852e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-03T09:01:00.000Z', '2026-12-26T04:33:41.679025Z', '01MARA0FRTRN1W1MQZA6DETZCX');
INSERT INTO notes VALUES ('01MARA0FRYGSF3EG1P1M3DP50F', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FRW68J17TA25AS901CJ', 'I moved to Tromso.', 0, 18, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 4.15716809429976852e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', '2026-12', NULL, 'moved', NULL, NULL, NULL, '2026-12-05T09:01:00.000Z', '2026-12-26T04:33:41.681869Z', '01MARA0FRYGSF3EG1P1M3DP50F');
INSERT INTO notes VALUES ('01MARA0FS2K7SFW5AF3VTKPNN6', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FS1Z2C4Q6QXZK5X7S4Z', 'walnuts make my throat swell', 0, 28, NULL, NULL, NULL, NULL, 'Matters when planning a dinner.', '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 4.15716809429976852e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-04T09:01:00.000Z', '2026-12-26T04:33:41.679615Z', '01MARA0FS2K7SFW5AF3VTKPNN6');
INSERT INTO notes VALUES ('01MARA0FS5X1FF8Q29J16347PN', '01MARA0FRHCN4BXWT1TQAR1R30', NULL, NULL, 'The user is allergic to walnuts.', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'inference', 'inferred', 'agent', 'contextual', 0.5, 0.7, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 'fact', 'limits', '2026-11-04T09:01:00.000Z', '2026-12-26T04:33:41.670189Z', '01MARA0FS5X1FF8Q29J16347PN');
INSERT INTO notes VALUES ('01MARA0FS7K57544R9DX0Z9HAW', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', NULL, 'I play the oboe', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.5, 4.03672711727312838e-01, 0.8, 2, 1, 0.0, 0, NULL, 0, 1.0, 0, NULL, 0, NULL, NULL, '2026-12-26T04:33:41.682692Z', NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-05T10:00:00.000Z', '2026-12-26T04:33:41.680905Z', '01MARA0FS7K57544R9DX0Z9HAW');
INSERT INTO notes VALUES ('01MARA0FS8PQYW3JN1KH4T9SQW', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', NULL, 'I play the oboe', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.5, 4.03672711727312838e-01, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 0, '01MARA0FS7K57544R9DX0Z9HAW', 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-06T10:00:00.000Z', '2026-12-26T04:33:41.681233Z', '01MARA0FS8PQYW3JN1KH4T9SQW');
INSERT INTO notes VALUES ('01MARA0FSKMJ2SZWJJQ8150C3J', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', NULL, 'I row on Mondays', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.5, 0.0, 0.3, 1, 1, -0.05, 0, NULL, 0, 1.0, 1, NULL, 1, '01MARA0FSNRPZNA7P5JE0P335V', NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '2026-11-07T10:00:00.000Z', '2026-12-26T04:33:41.687679Z', '01MARA0FSKMJ2SZWJJQ8150C3J');
INSERT INTO notes VALUES ('01MARA0FSNRPZNA7P5JE0P335V', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', NULL, 'I row on Tuesdays', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'user_confirmed', 'user', 'contextual', 0.5, 3.55716809429976854e-01, 1.0, 1, 1, 0.0, 0, NULL, 0, 1.0, 1, NULL, 0, NULL, '01MARA0FSKMJ2SZWJJQ8150C3J', NULL, NULL, NULL, NULL, NULL, NULL, NULL, '2026-12-26T04:33:41.685Z', '2026-12-26T04:33:41.689191Z', '01MARA0FSNRPZNA7P5JE0P335V');
INSERT INTO notes VALUES ('01MARA0FSVTRB5R37P1HF48DDG', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '01MARA0FSTMB9TK58QWHQ39E5Z', 'My bike is rusty', 0, 16, NULL, NULL, NULL, NULL, NULL, '[]', '[]', 'observation', 'organic', 'user', 'contextual', 0.6, 0.4, 0.8, 1, 1, 0.0, 0, NULL, 0, 1.0, 1, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, '2026-12-06T09:01:00.000Z', '2026-12-26T04:33:41.692923Z', '01MARA0FSVTRB5R37P1HF48DDG');
INSERT INTO links VALUES ('01MARA0FS0F5MRSAYDTEFY1954', '01MARA0FRYGSF3EG1P1M3DP50F', '01MARA0FRTRN1W1MQZA6DETZCX', 'supersedes', 1.0, '2026-12-26T04:33:41.664Z', '{"old_quote": "I live in Bergen", "new_quote": "I moved to Tromso."}');
INSERT INTO links VALUES ('01MARA0FS6YM71MH74K3G9A6BR', '01MARA0FS5X1FF8Q29J16347PN', '01MARA0FS2K7SFW5AF3VTKPNN6', 'derived_from', 1.0, '2026-12-26T04:33:41.671Z', '{"quote": "walnuts make my throat swell", "disputed_by": null}');
INSERT INTO task_queue VALUES ('01MARA0FRKMB738AAW07B3SA2M', 'derive', '{"message_id": "01MARA0FRKMB738AAW07B3SA2K", "session_id": "01MARA0FRJEMW97ZH3S4SJW0M1", "peer_id": "01MARA0FRHCN4BXWT1TQAR1R30", "content": "The roof leaks again. I''m saving for a new one.", "created_at": "2026-11-02T09:01:00.000Z", "timezone": null, "preceding_turns": []}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.651Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FRM18PHHD6EJK2CVB4C', 'index_message', '{"message_id": "01MARA0FRKMB738AAW07B3SA2K"}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.652Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FRS86A640F79TH4GNVB', 'derive', '{"message_id": "01MARA0FRREPBHNGTMS4HG02KB", "session_id": "01MARA0FRJEMW97ZH3S4SJW0M1", "peer_id": "01MARA0FRHCN4BXWT1TQAR1R30", "content": "I live in Bergen with my sister Ana.", "created_at": "2026-11-03T09:01:00.000Z", "timezone": null, "preceding_turns": [{"id": "01MARA0FRKMB738AAW07B3SA2K", "role": "user", "content": "The roof leaks again. I''m saving for a new one."}]}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.657Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FRS86A640F79TH4GNVC', 'index_message', '{"message_id": "01MARA0FRREPBHNGTMS4HG02KB"}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.657Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FRXHFDTC6V1EE4BQB3D', 'derive', '{"message_id": "01MARA0FRW68J17TA25AS901CJ", "session_id": "01MARA0FRJEMW97ZH3S4SJW0M1", "peer_id": "01MARA0FRHCN4BXWT1TQAR1R30", "content": "I moved to Tromso.", "created_at": "2026-12-05T09:01:00.000Z", "timezone": null, "preceding_turns": [{"id": "01MARA0FRKMB738AAW07B3SA2K", "role": "user", "content": "The roof leaks again. I''m saving for a new one."}, {"id": "01MARA0FRREPBHNGTMS4HG02KB", "role": "user", "content": "I live in Bergen with my sister Ana."}]}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.661Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FRXHFDTC6V1EE4BQB3E', 'index_message', '{"message_id": "01MARA0FRW68J17TA25AS901CJ"}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.661Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FS2K7SFW5AF3VTKPNN4', 'derive', '{"message_id": "01MARA0FS1Z2C4Q6QXZK5X7S4Z", "session_id": "01MARA0FRJEMW97ZH3S4SJW0M1", "peer_id": "01MARA0FRHCN4BXWT1TQAR1R30", "content": "walnuts make my throat swell", "created_at": "2026-11-04T09:01:00.000Z", "timezone": null, "preceding_turns": [{"id": "01MARA0FRREPBHNGTMS4HG02KB", "role": "user", "content": "I live in Bergen with my sister Ana."}, {"id": "01MARA0FRW68J17TA25AS901CJ", "role": "user", "content": "I moved to Tromso."}]}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.666Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FS2K7SFW5AF3VTKPNN5', 'index_message', '{"message_id": "01MARA0FS1Z2C4Q6QXZK5X7S4Z"}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.666Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FSTMB9TK58QWHQ39E60', 'derive', '{"message_id": "01MARA0FSTMB9TK58QWHQ39E5Z", "session_id": "01MARA0FRJEMW97ZH3S4SJW0M1", "peer_id": "01MARA0FRHCN4BXWT1TQAR1R30", "content": "My bike is rusty", "created_at": "2026-12-06T09:01:00.000Z", "timezone": null, "preceding_turns": [{"id": "01MARA0FRW68J17TA25AS901CJ", "role": "user", "content": "I moved to Tromso."}, {"id": "01MARA0FS1Z2C4Q6QXZK5X7S4Z", "role": "user", "content": "walnuts make my throat swell"}]}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.690Z', NULL, NULL, NULL);
INSERT INTO task_queue VALUES ('01MARA0FSTMB9TK58QWHQ39E61', 'index_message', '{"message_id": "01MARA0FSTMB9TK58QWHQ39E5Z"}', 'pending', 0, 0, 6, NULL, '2026-12-26T04:33:41.691Z', NULL, NULL, NULL);
INSERT INTO feedback_events VALUES ('01MARA0FSQ1ZCQCFB940T150CY', '01MARA0FRHCN4BXWT1TQAR1R30', '01MARA0FRJEMW97ZH3S4SJW0M1', '["01MARA0FSKMJ2SZWJJQ8150C3J"]', 'correction', 'I row on Tuesdays', NULL, '2026-12-26T04:33:41.688Z');
CREATE VIEW user_messages AS
                SELECT rowid, content FROM messages WHERE role = 'user';
CREATE VIRTUAL TABLE notes_fts USING fts5(
                content, clear_text, context_description, keywords, tags,
                content='notes', content_rowid='rowid',
                tokenize='porter unicode61'
            );
CREATE VIRTUAL TABLE messages_fts USING fts5(
                content, content='user_messages', content_rowid='rowid',
                tokenize='porter unicode61'
            );
INSERT INTO notes_fts(notes_fts) VALUES ('rebuild');
INSERT INTO messages_fts(messages_fts) VALUES ('rebuild');
CREATE TRIGGER notes_ai AFTER INSERT ON notes BEGIN
                INSERT INTO notes_fts(rowid, content, clear_text, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.clear_text, new.context_description, new.keywords, new.tags);
            END;
CREATE TRIGGER notes_ad AFTER DELETE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, clear_text, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.clear_text, old.context_description, old.keywords, old.tags);
            END;
CREATE TRIGGER notes_au AFTER UPDATE ON notes BEGIN
                INSERT INTO notes_fts(notes_fts, rowid, content, clear_text, context_description, keywords, tags)
                VALUES ('delete', old.rowid, old.content, old.clear_text, old.context_description, old.keywords, old.tags);
                INSERT INTO notes_fts(rowid, content, clear_text, context_description, keywords, tags)
                VALUES (new.rowid, new.content, new.clear_text, new.context_description, new.keywords, new.tags);
            END;
CREATE TRIGGER messages_ai AFTER INSERT ON messages
            WHEN new.role = 'user' BEGIN
                INSERT INTO messages_fts(rowid, content) VALUES (new.rowid, new.content);
            END;
CREATE TRIGGER messages_ad AFTER DELETE ON messages
            WHEN old.role = 'user' BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                VALUES ('delete', old.rowid, old.content);
            END;
CREATE TRIGGER messages_au AFTER UPDATE OF content, role ON messages BEGIN
                INSERT INTO messages_fts(messages_fts, rowid, content)
                SELECT 'delete', old.rowid, old.content WHERE old.role = 'user';
                INSERT INTO messages_fts(rowid, content)
                SELECT new.rowid, new.content WHERE new.role = 'user';
            END;
CREATE INDEX idx_sessions_peer_id ON sessions(peer_id);
CREATE INDEX idx_sessions_started_at ON sessions(started_at);
CREATE INDEX idx_messages_session_id ON messages(session_id);
CREATE INDEX idx_messages_created_at ON messages(created_at);
CREATE INDEX idx_message_chunks_message_id ON message_chunks(message_id);
CREATE INDEX idx_notes_peer_id ON notes(peer_id);
CREATE INDEX idx_notes_source_message_id ON notes(source_message_id);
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

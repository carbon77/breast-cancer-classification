-- migrate:up
CREATE TABLE active_model (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    name text NOT NULL
);

-- migrate:down
DROP TABLE active_model;

-- migrate:up
CREATE TABLE model_overload (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    enabled boolean NOT NULL
);

-- migrate:down
DROP TABLE model_overload;

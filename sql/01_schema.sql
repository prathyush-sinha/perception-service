-- Phase 1, step 4: Neon schema for the BDD100K manifest.
-- Safe to re-run: creates only what is missing. To start over, run
--   DROP VIEW IF EXISTS objects_clean; DROP TABLE IF EXISTS objects, images;
-- (02_load_neon.ipynb does this when RESET = True).

CREATE TABLE IF NOT EXISTS images (
    image_name     text     PRIMARY KEY,
    split          text     NOT NULL CHECK (split IN ('train', 'val')),
    weather        text     NOT NULL,   -- 'undefined' is a real value, not NULL
    scene          text     NOT NULL,
    timeofday      text     NOT NULL,
    n_objects      smallint NOT NULL,   -- counts exclude degenerate boxes
    n_car          smallint NOT NULL,
    n_person       smallint NOT NULL,
    n_rider        smallint NOT NULL,
    in_subset_20k  boolean  NOT NULL    -- fixed-seed 20k subset (seed 42)
);

-- One row per box2d object. Weather / scene / timeofday live on images (join on image_name).
CREATE TABLE IF NOT EXISTS objects (
    image_name           text     NOT NULL REFERENCES images (image_name),
    object_id            bigint   NOT NULL,
    category             text     NOT NULL,   -- all 10 box2d categories
    x1                   real     NOT NULL,
    y1                   real     NOT NULL,
    x2                   real     NOT NULL,
    y2                   real     NOT NULL,
    width                real     NOT NULL,
    height               real     NOT NULL,
    area                 real     NOT NULL,
    size_bucket          text     NOT NULL CHECK (size_bucket IN ('small', 'medium', 'large')),
    occluded             boolean,
    truncated            boolean,
    traffic_light_color  text,
    is_degenerate        boolean  NOT NULL,   -- zero width or height; kept, filtered via objects_clean
    PRIMARY KEY (image_name, object_id)
);

CREATE INDEX IF NOT EXISTS images_slice_idx  ON images (weather, scene, timeofday);
CREATE INDEX IF NOT EXISTS images_subset_idx ON images (in_subset_20k);
CREATE INDEX IF NOT EXISTS objects_cat_idx   ON objects (category, size_bucket);

-- Boxes to use for analysis: degenerate boxes removed.
CREATE OR REPLACE VIEW objects_clean AS
SELECT * FROM objects WHERE NOT is_degenerate;

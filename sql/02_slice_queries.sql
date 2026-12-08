-- Phase 1, step 4: slice-analysis queries on the Neon manifest.
-- Each query starts with a "-- name:" line; 02_load_neon.ipynb runs them in order.
-- Boxes come from objects_clean (degenerate boxes excluded).
-- Target classes for the project: car, person (pedestrian), rider + bike (cyclist).

-- name: images_by_weather_timeofday
-- Image count per weather x time of day, full 80k and 20k subset.
SELECT weather, timeofday,
       count(*)                                  AS n_images,
       count(*) FILTER (WHERE in_subset_20k)     AS n_subset
FROM images
GROUP BY weather, timeofday
ORDER BY weather, timeofday;

-- name: images_by_scene
SELECT scene,
       count(*)                                  AS n_images,
       count(*) FILTER (WHERE in_subset_20k)     AS n_subset
FROM images
GROUP BY scene
ORDER BY n_images DESC;

-- name: thin_slices
-- Attribute values with fewer than 500 images: too thin to evaluate on alone.
SELECT attribute, value, n_images, n_subset
FROM (
    SELECT 'weather' AS attribute, weather AS value, count(*) AS n_images,
           count(*) FILTER (WHERE in_subset_20k) AS n_subset FROM images GROUP BY weather
    UNION ALL
    SELECT 'scene', scene, count(*), count(*) FILTER (WHERE in_subset_20k) FROM images GROUP BY scene
    UNION ALL
    SELECT 'timeofday', timeofday, count(*), count(*) FILTER (WHERE in_subset_20k) FROM images GROUP BY timeofday
) s
WHERE n_images < 500
ORDER BY n_images;

-- name: subset_vs_full
-- Does the 20k subset keep the full-data mix? Share (%) of images per weather / time of day.
SELECT 'weather' AS attribute, weather AS value,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2)                             AS pct_full,
       round(100.0 * count(*) FILTER (WHERE in_subset_20k)
             / sum(count(*) FILTER (WHERE in_subset_20k)) OVER (), 2)                AS pct_subset
FROM images GROUP BY weather
UNION ALL
SELECT 'timeofday', timeofday,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2),
       round(100.0 * count(*) FILTER (WHERE in_subset_20k)
             / sum(count(*) FILTER (WHERE in_subset_20k)) OVER (), 2)
FROM images GROUP BY timeofday
ORDER BY attribute, pct_full DESC;

-- name: size_mix_per_category
-- Share of small / medium / large boxes per category.
SELECT category,
       count(*) AS n_boxes,
       round(100.0 * avg((size_bucket = 'small')::int), 1)  AS pct_small,
       round(100.0 * avg((size_bucket = 'medium')::int), 1) AS pct_medium,
       round(100.0 * avg((size_bucket = 'large')::int), 1)  AS pct_large
FROM objects_clean
GROUP BY category
ORDER BY n_boxes DESC;

-- name: small_target_objects_by_timeofday
-- Small-box share for the target classes, by time of day (night + small = hard).
SELECT o.category, i.timeofday,
       count(*) AS n_boxes,
       round(100.0 * avg((o.size_bucket = 'small')::int), 1) AS pct_small
FROM objects_clean o
JOIN images i USING (image_name)
WHERE o.category IN ('car', 'person', 'rider', 'bike')
GROUP BY o.category, i.timeofday
ORDER BY o.category, i.timeofday;

-- name: occlusion_by_weather
-- Occluded / truncated rate per target class and weather.
SELECT o.category, i.weather,
       count(*) AS n_boxes,
       round(100.0 * avg(o.occluded::int), 1)  AS pct_occluded,
       round(100.0 * avg(o.truncated::int), 1) AS pct_truncated
FROM objects_clean o
JOIN images i USING (image_name)
WHERE o.category IN ('car', 'person', 'rider', 'bike')
GROUP BY o.category, i.weather
ORDER BY o.category, n_boxes DESC;

-- name: median_box_area_day_vs_night
SELECT o.category, i.timeofday,
       count(*) AS n_boxes,
       round(percentile_cont(0.5) WITHIN GROUP (ORDER BY o.area)::numeric, 0) AS median_area_px
FROM objects_clean o
JOIN images i USING (image_name)
WHERE o.category IN ('car', 'person', 'rider', 'bike')
  AND i.timeofday IN ('daytime', 'night')
GROUP BY o.category, i.timeofday
ORDER BY o.category, i.timeofday;

-- name: crowding
-- How crowded images are (counts exclude degenerate boxes).
SELECT split,
       percentile_disc(0.5)  WITHIN GROUP (ORDER BY n_objects) AS p50_objects,
       percentile_disc(0.9)  WITHIN GROUP (ORDER BY n_objects) AS p90_objects,
       max(n_objects)                                          AS max_objects,
       count(*) FILTER (WHERE n_objects = 0)                   AS n_empty
FROM images
GROUP BY split;

-- name: hard_case_candidates
-- Images with a small pedestrian or cyclist at night or in bad weather: pool for the step 6 hard-case set.
SELECT i.timeofday, i.weather,
       count(DISTINCT i.image_name)                                       AS n_images,
       count(DISTINCT i.image_name) FILTER (WHERE i.in_subset_20k)        AS n_subset
FROM images i
JOIN objects_clean o USING (image_name)
WHERE o.category IN ('person', 'rider', 'bike')
  AND o.size_bucket = 'small'
  AND (i.timeofday = 'night' OR i.weather IN ('rainy', 'snowy', 'foggy'))
GROUP BY i.timeofday, i.weather
ORDER BY n_images DESC;

-- name: degenerate_by_category
SELECT category, count(*) AS n_degenerate
FROM objects
WHERE is_degenerate
GROUP BY category
ORDER BY n_degenerate DESC;

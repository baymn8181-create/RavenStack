CREATE DATABASE Ravenstack_Analytics;

SELECT usage_id, COUNT(*) AS duplicate_count
FROM ravenstack_feature_usage
GROUP BY usage_id
HAVING COUNT(*) > 1;


WITH CTE AS (
    SELECT *, ROW_NUMBER() OVER (PARTITION BY usage_id ORDER BY (SELECT NULL)) as rn
    FROM ravenstack_feature_usage
)
DELETE FROM CTE WHERE rn > 1;




-- Business questions answered on the TRAINING customers (table: customers).
-- Churn is stored as 0/1, so AVG(Churn) is the churn rate.
-- Each "-- name:" line labels the query below it, so Python can run it by name.

-- name: overall
-- How many customers are there, and how many churned?
SELECT
    COUNT(*)                         AS customers,
    SUM(Churn)                       AS churned,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct
FROM customers;

-- name: by_plan
-- Does the plan matter, and how much monthly fee income left with churned customers?
SELECT
    Subscription_Type,
    COUNT(*)                         AS customers,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct,
    SUM(Monthly_Fee * Churn)         AS monthly_fees_lost
FROM customers
GROUP BY Subscription_Type
ORDER BY churn_pct DESC;

-- name: by_inactivity
-- How does churn change as customers go quiet? (CASE builds the bands)
SELECT
    CASE
        WHEN Days_Inactive <= 7  THEN '0-7 days'
        WHEN Days_Inactive <= 14 THEN '8-14 days'
        WHEN Days_Inactive <= 21 THEN '15-21 days'
        ELSE '22+ days'
    END                              AS inactivity_band,
    COUNT(*)                         AS customers,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct
FROM customers
GROUP BY inactivity_band
ORDER BY MIN(Days_Inactive);

-- name: by_engagement
-- Compare five equal-sized engagement groups. (CTE + NTILE window function)
WITH ranked AS (
    SELECT
        Churn,
        Content_Engagement,
        NTILE(5) OVER (ORDER BY Content_Engagement, Customer_ID) AS engagement_fifth
    FROM customers
)
SELECT
    engagement_fifth,
    MIN(Content_Engagement)          AS lowest_score,
    MAX(Content_Engagement)          AS highest_score,
    COUNT(*)                         AS customers,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct
FROM ranked
GROUP BY engagement_fifth
ORDER BY engagement_fifth;

-- name: payment_and_renewal
-- Do payment failures and auto-renewal combine? (HAVING hides tiny groups)
SELECT
    Auto_Renewal,
    CASE WHEN Payment_Failures >= 2 THEN '2+' ELSE CAST(Payment_Failures AS TEXT) END
                                     AS payment_failures,
    COUNT(*)                         AS customers,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct
FROM customers
GROUP BY 1, 2
HAVING COUNT(*) >= 50
ORDER BY 1, 2;

-- name: warning_signs
-- Does churn rise with the number of warning signs a customer shows?
WITH flagged AS (
    SELECT
        Churn,
        (Days_Inactive > 14)
        + (Content_Engagement < 25)
        + (Payment_Failures >= 1)
        + (Auto_Renewal = 'No')      AS warning_signs
    FROM customers
)
SELECT
    warning_signs,
    COUNT(*)                         AS customers,
    ROUND(100.0 * AVG(Churn), 1)     AS churn_pct
FROM flagged
GROUP BY warning_signs
ORDER BY warning_signs;

# Data Dictionary and Technical Hand-off Specification

**Project Title**: E-Commerce Customer Churn & Purchasing Behavior  
**Course Code & Name**: CISC7204 Data Science and Data Visualization (Fall 2026, Class B, Team 05)  
**Authors**: LU YINHAI & WANG CUI (Project Analysts — Data Collector & Project Tracker)  
**Recipient / Hand-off Team**: CHEN ZEYING, LI RUOQI, JI FANXI (Project Analysts & Quality Reviewers)  
**Coordinator & Reporter**: HAO XINYI (Team Leader)  

---

## 1. Overview of Delivered Assets

| File Name | Format | Size / Records | Description |
| :--- | :--- | :--- | :--- |
| `01_data_cleaning_and_preprocessing.ipynb` | Jupyter Notebook | Fully executed with plots | Direct-read exploratory data analysis (EDA) and data quality verification notebook. |
| `data_cleaning_pipeline.py` | Python Script | Executable pipeline | End-to-end automated multi-table joins, cleaning, and feature engineering script. |
| `cleaned_orders_features.csv` | CSV Dataset | 30.55 MB / 96,456 rows | **Order-level master table**: delivery duration, delay days, review scores, discount rates. |
| `cleaned_customer_features.csv` | CSV Dataset | 13.78 MB / 93,336 rows | **Customer-level master table**: RFM metrics, repeat customer flag, 90d/180d churn labels. |
| `README.md` | Markdown Document | Reference guide | Summary of raw Kaggle Olist and UCI benchmark datasets. |

---

## 2. Order-Level Master Table (`cleaned_orders_features.csv`)

Each row represents an authentic delivered order (`order_id`), consolidating items, payments, customer metadata, and review evaluations.

| Column Name | Data Type | Null % | Definition & Construction | Range / Example |
| :--- | :--- | :--- | :--- | :--- |
| `order_id` | String | 0% | Unique alphanumeric order identifier | 32-character hex |
| `customer_id` | String | 0% | Per-order customer key (used to join raw tables) | 32-character hex |
| `customer_unique_id` | String | 0% | **Unique customer identifier** (used to track repeat orders) | 32-character hex |
| `order_status` | String | 0% | Order fulfillment status (strictly filtered to `delivered`) | `delivered` |
| `order_purchase_timestamp` | Datetime | 0% | Timestamp when the order was purchased | `2017-10-02 10:56:33` |
| `order_approved_at` | Datetime | <0.1% | Timestamp of payment confirmation | `2017-10-02 11:07:15` |
| `order_delivered_carrier_date` | Datetime | <0.1% | Timestamp when order was handed to logistics carrier | `2017-10-04 19:55:00` |
| `order_delivered_customer_date`| Datetime | 0% | Timestamp when customer received the delivery | `2017-10-10 21:25:13` |
| `order_estimated_delivery_date`| Datetime | 0% | Promised / estimated delivery date | `2017-10-18 00:00:00` |
| `customer_city` | String | 0% | Customer residence city | `sao paulo`, `rio de janeiro` |
| `customer_state` | String | 0% | Customer residence state code | `SP`, `RJ`, `MG`, etc. |
| `item_count` | Integer | 0% | Total number of items purchased in the order | 1 ~ 21 |
| `total_items_price` | Float | 0% | Total item price excluding freight (BRL R$) | 0.85 ~ 13,440.00 |
| `total_freight_value` | Float | 0% | Total shipping freight charged (BRL R$) | 0.00 ~ 1,794.96 |
| `freight_ratio` | Float | 0% | Proportion of freight over total value (`freight / (price + freight)`) | 0.0000 ~ 0.9500 |
| `main_category` | String | 0% | Dominant product category translated to English | `bed_bath_table`, `health_beauty` |
| `total_payment` | Float | 0% | Total payment value recorded (BRL R$) | 9.59 ~ 13,664.08 |
| `voucher_payment` | Float | 0% | Value redeemed via promotional vouchers / discounts | 0.00 ~ 3,184.34 |
| `voucher_discount_rate` | Float | 0% | **Core Predictor**: Discount rate (`voucher_payment / total_payment`) | 0.0000 ~ 1.0000 |
| `has_voucher_discount` | Integer | 0% | Binary indicator: whether a voucher was applied (1 = Yes, 0 = No) | 0 or 1 |
| `primary_payment_type` | String | 0% | Main payment method utilized | `credit_card`, `boleto`, `voucher` |
| `review_score` | Float | 0% | **Core Predictor**: Customer review rating | 1.0 ~ 5.0 |
| `is_bad_review` | Integer | 0% | Binary indicator: negative feedback (1 = score <= 2, 0 = otherwise) | 0 or 1 |
| `is_good_review` | Integer | 0% | Binary indicator: positive feedback (1 = score >= 4, 0 = otherwise) | 0 or 1 |
| `has_review_comment` | Integer | 0% | Binary indicator: whether textual comments were left | 0 or 1 |
| `delivery_duration_days` | Float | 0% | **Core Predictor**: Actual transit time (`delivered_date - purchase_date`) | 0.53 ~ 175.00 days |
| `estimated_duration_days` | Float | 0% | Estimated transit time (`estimated_date - purchase_date`) | 3.00 ~ 155.00 days |
| `delivery_delay_days` | Float | 0% | **Delay Duration**: (`delivered_date - estimated_date`), >0 = Late | -146.00 ~ 170.00 days |
| `is_delayed` | Integer | 0% | Binary indicator: whether the order was delayed | 0 or 1 |

---

## 3. Customer-Level Master Table (`cleaned_customer_features.csv`)

Aggregated by unique customer (`customer_unique_id`). This dataset is directly prepared for **Customer Churn Prediction (Classification / Survival Analysis)** and **Repeat Purchasing Frequency Modeling**.

| Column Name | Data Type | Null % | Definition & Construction | Modeling Role |
| :--- | :--- | :--- | :--- | :--- |
| `customer_unique_id` | String | 0% | Unique individual customer identifier | Primary Key (ID only) |
| `order_count` | Integer | 0% | **Frequency (F)**: Total lifetime orders placed | Count Target / Poisson Regression |
| `is_repeat_customer` | Integer | 0% | **Primary Target 1**: Repeat buyer indicator (`order_count > 1`) | **Binary Classification Target** |
| `first_purchase_date` | Datetime | 0% | Timestamp of customer's first order | Cohort / Lifespan baseline |
| `last_purchase_date` | Datetime | 0% | Timestamp of customer's most recent order | Activity tracking |
| `customer_lifespan_days`| Float | 0% | Days elapsed between first and last purchase | Duration for Survival Analysis |
| `recency_days` | Float | 0% | **Recency (R)**: Days elapsed since last order to dataset cutoff | Continuous Churn Risk |
| `is_churned_180d` | Integer | 0% | **Primary Target 2**: Churn flag (180 days inactive = 1, active = 0) | **Standard Churn Classification Target** |
| `is_churned_90d` | Integer | 0% | Alternative churn flag (90 days inactive = 1, active = 0) | Sensitivity Benchmark Target |
| `total_spent` | Float | 0% | **Monetary (M)**: Lifetime total expenditure (BRL R$) | RFM Customer Value Feature |
| `avg_order_value` | Float | 0% | Average order value (AOV) per transaction | Spending propensity |
| `avg_delivery_duration_days` | Float | 0% | **Core Predictor**: Average delivery time experienced (days) | Logistics impact on retention |
| `max_delivery_delay_days` | Float | 0% | Maximum delivery delay experienced by customer | Worst-case friction experience |
| `has_experienced_delay` | Integer | 0% | Binary indicator: customer ever encountered delivery delay | Key logistic risk predictor |
| `avg_review_score` | Float | 0% | **Core Predictor**: Mean review rating submitted by customer | Customer satisfaction predictor |
| `min_review_score` | Float | 0% | Lowest review rating submitted by customer | Critical negative sentiment trigger |
| `has_given_bad_review` | Integer | 0% | Binary indicator: customer ever submitted a 1- or 2-star review | Churn predictor |
| `avg_voucher_discount_rate` | Float | 0% | **Core Predictor**: Mean voucher discount rate applied | Pricing sensitivity & incentive |
| `has_used_voucher` | Integer | 0% | Binary indicator: customer ever utilized discount voucher | Customer segment indicator |
| `avg_freight_ratio` | Float | 0% | Average freight-to-total expenditure ratio | Shipping fee tolerance |
| `customer_state` | String | 0% | Customer primary geographic state | Regional dummy / categorical control |
| `customer_city` | String | 0% | Customer primary city | Regional granular analysis |

---

## 4. Alignment with Core Research Question & Modeling Suggestions

### Research Question:
> *"To what extent do delivery times, discount rates, and customer review scores predict customer churn and repeat purchase frequency?"*

### Recommendations for Module 2 Analysts (Modeling & Review):
1. **Supervised Binary Classification (Churn Prediction)**:
   - Target variable: `is_churned_180d` or `is_repeat_customer`.
   - Baseline Model: **Logistic Regression** (provides interpretable odds ratios for each extra delivery day and score increase).
   - Non-linear Model: **Random Forest / XGBoost** (evaluates non-linear feature importance and interaction effects).
2. **RFM Segmentation**:
   - Apply K-Means clustering on normalized `recency_days`, `order_count`, and `total_spent` to segment customers into Champions, Potential Loyalists, At Risk, and Lost segments.
3. **Survival Analysis**:
   - Model the time-to-event (customer attrition) using the **Cox Proportional Hazards Model** with `customer_lifespan_days` or `recency_days`.

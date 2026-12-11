# 价格与成本水平：来源清单（2026-11-22 查证）

这是一份原始记录，供修订设计文档 3.2 节和数学规格时取数用。每条结论先由一个查证者给出，再由另一个核验者独立重新打开原始来源核对。条目正文是查证者和核验者的英文原文，没有改写。

- 共 62 条：51 条确认，10 条更正，1 条无法核实（9 结尾定价的效果大小）。
- 标注 own computation 的分位数是查证者在数据样本上自己算的，不是来源文档里印的数字。
- 许可一栏是查证者对条款的理解，不是法律意见。

---

## 一、零售价水平（带商品级价格的公开数据）

### retail-A1 · Amazon Reviews 2023 (McAuley Lab) - schema, size, licence

- 核验：已确认
- 结论：Item metadata has a price field (float, US dollars at time of crawling) plus main_category, title, average_rating, rating_number, store, categories (hierarchical list), details (dict: brand, materials, sizes, and in practice Item Weight / Product Dimensions / Package Dimensions), parent_asin, bought_together. Reviews span May 1996 to Sep 2023; paper abstract cites over 570 million reviews and 48 million items. Relevant category files: Toys_and_Games 890.7K items (2.64 GB jsonl), Clothing_Shoes_and_Jewelry 7.2M items (17.96 GB), Cell_Phones_and_Accessories 1.3M items (4.02 GB), Electronics 1.6M items (5.25 GB; holds most cables and chargers). The documentation gives no price coverage figure and no price summary statistics.
- 来源：Amazon Reviews 2023 project page and Hugging Face dataset card (McAuley Lab, UCSD); Hou et al. 2024, arXiv 2403.03952 — https://amazon-reviews-2023.github.io/
- 许可：Not stated on the project page or the Hugging Face card (no licence tag; only a citation request and a 2024 McAuley Lab copyright footer). The companion code repository github.com/hyp1231/AmazonReviews2023 is labelled MIT, which covers code, not data. Publish fitted parameters: not stated (aggregate statistics are routinely published by researchers). Redistribute data: not stated. Commercial use: not stated.
- 在模拟器里的用法：Secondary anchor and the only large source that joins price with weight/dimensions, rating and rating count per item. Use fitted parameters only (category log-price mean/sd, price-weight slope), do not ship rows.
- 局限：No licence. Price is a single crawl-time value (roughly 2023), not a history. Price is missing for most items (see A2). Amazon marketplace, not an own-store seller.

### retail-A2 · Amazon Reviews 2023 - price coverage and price quantiles (own sample)

- 核验：已确认
- 结论：Own computation on stratified byte-range samples of the raw meta_*.jsonl files (16-20 chunks of 2 MB per file; 10,202-12,894 items per category). Share of items with a price: Toys_and_Games 47.6%, Electronics 33.1%, Clothing_Shoes_and_Jewelry 20.4%, Cell_Phones_and_Accessories 19.7%. Price quantiles in USD (p10 / p25 / p50 / p75 / p90): Toys 7.48 / 11.79 / 18.90 / 32.89 / 66.35 (ln-mean 2.98, ln-sd 1.01); Cell phones and accessories 6.99 / 9.99 / 12.99 / 16.99 / 25.99 (ln-mean 2.62, ln-sd 0.66); Clothing, shoes, jewelry 9.99 / 14.99 / 22.00 / 39.90 / 87.68 (ln-mean 3.24, ln-sd 0.91); Electronics 7.99 / 11.98 / 21.98 / 59.99 / 188.99 (ln-mean 3.40, ln-sd 1.26). Sub-categories (p25 / p50 / p75): basic phone cases 9.99 / 12.92 / 16.99 (n=788); screen protectors 6.99 / 8.99 / 12.14 (n=216); phone chargers and power adapters 11.99 / 17.49 / 29.99 (n=111); cables in the Electronics file 7.99 / 10.96 / 19.44 (n=365); women's clothing 16.88 / 24.89 / 37.88 (n=494); men's clothing 18.96 / 28.74 / 49.98 (n=190); pre-kindergarten toys 12.99 / 19.26 / 29.99 (n=750); board games 16.71 / 24.99 / 48.78 (n=189). Share of prices ending in .99: 46% toys, 62% cell-phone accessories, 52% clothing.
- 来源：Own computation from HTTP range samples of McAuley-Lab/Amazon-Reviews-2023 raw/meta_categories files on Hugging Face — https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- 许可：Not stated (see A1).
- 在模拟器里的用法：Draw a synthetic product's base retail price from a category log-normal (or from the empirical quantiles) and assign sub-category tiers (case, screen protector, cable, charger). Agreement with B1 medians within about 10% gives confidence in the level.
- 局限：Sample, not the full file: about 2,000-5,000 priced items per category, so sub-category cells are small. Missing prices are probably not random (delisted or unavailable items lack a price), so the priced subset over-represents live listings. Chunks are contiguous byte ranges, so mild clustering by file order is possible.

### retail-A3 · Amazon Reviews 2023 - weight/dimension fields and joint distribution with price (own sample)

- 核验：已确认
- 结论：Own computation on the same samples. A weight could be parsed from details (Item Weight, or the weight embedded in Package/Product Dimensions) for 89% of toys, 85% of cell-phone accessories, 85% of electronics and 78% of clothing items; some Dimensions key is present for 87% / 84% / 83% / 76%. Items with both a price and weight-or-dimensions: 44% of toys, 18% of cell-phone accessories, 10% of clothing. Item weight quartiles in pounds (p25 / p50 / p75): toys 0.15 / 0.44 / 1.08; cell-phone accessories 0.05 / 0.11 / 0.20; clothing 0.26 / 0.55 / 1.00. Correlation of ln price with ln weight and OLS slope: toys 0.52 and 0.29; cell-phone accessories 0.28 and 0.15; clothing 0.36 and 0.20; electronics 0.59 and 0.40. Median rating_number among priced items: 36 toys, 22 cell-phone accessories, 19 clothing (p90 about 310-510).
- 来源：Own computation from HTTP range samples of McAuley-Lab/Amazon-Reviews-2023 raw/meta_categories files — https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023
- 许可：Not stated (see A1).
- 在模拟器里的用法：Generate weight jointly with price (bivariate log-normal with the category correlation), which then drives freight and fulfilment cost per unit; generate review counts from a heavy-tailed distribution with these medians.
- 局限：Weights are seller-entered and noisy; clothing weight mostly comes from Package Dimensions. Regex parsing of free-text weights; units mixed (ounces, pounds, grams).

### retail-B1 · Amazon Products Dataset 2023 (1.4M products) - US price levels by category (own computation on full file)

- 核验：已确认
- 结论：Kaggle dataset by asaniczka, scraped from amazon.com in Sep 2023. Files: amazon_products.csv (1,426,337 rows; columns asin, title, imgUrl, productURL, stars, reviews, price, listPrice, category_id, isBestSeller, boughtInLastMonth) and amazon_categories.csv (248 categories). Price > 0 for 97.7% of rows. Own computation, USD (p10 / p25 / p50 / p75 / p90, then ln-mean and ln-sd). All items: 8.47 / 11.99 / 19.99 / 36.96 / 81.47, 3.15, 0.94. Toys (25 toy/game/party categories, n=145,890): 8.95 / 11.99 / 17.99 / 27.99 / 46.05, 2.96, 0.71. Apparel (men's, women's, boys', girls', baby clothing, n=105,879): 12.75 / 16.99 / 23.75 / 32.99 / 47.99, 3.19, 0.58. Cell Phones & Accessories (n=3,444): 6.99 / 9.60 / 13.99 / 21.99 / 39.00, 2.77, 0.77. Electronics accessories (Accessories & Supplies, tablet and laptop accessories, headphones, storage, n=37,324): 8.99 / 13.99 / 23.99 / 47.63 / 115.11, 3.34, 1.04. Single categories (median): Women's Clothing 29.99, Men's Clothing 32.50, Girls' Clothing 22.00, Boys' Clothing 21.99, Stuffed Animals & Plush 19.91, Building Toys 27.99, Puzzles 16.99, Novelty Toys 13.89, Party Decorations 11.99. Median weighted by boughtInLastMonth is lower than the unweighted median: 16.99 toys, 19.98 apparel, 15.98 all items. 54.1% of prices end in .99.
- 来源：Kaggle: asaniczka, Amazon Products Dataset 2023 (1.4M Products); own computation on amazon_products.csv — https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products
- 许可：Kaggle licence field: ODC Attribution License (ODC-By). Publish fitted parameters: yes, with attribution. Redistribute data: yes under ODC-By, with attribution. Commercial use: allowed by ODC-By. Caveat: the licence is declared by the uploader of scraped Amazon pages; it cannot grant rights the uploader does not hold, and Amazon's own site terms are a separate matter.
- 在模拟器里的用法：Primary anchor for per-category retail price distributions and price tiers: sample ln(price) from Normal(mu, sd) per category, snap to .99 endings with probability about 0.5. Use the sales-weighted median to place the demand-weighted price point below the catalogue median.
- 局限：Three years old (Sep 2023); adjust for inflation if a 2026 level is wanted. Search-result level data: no weight, no seller count, one price per ASIN. The reviews column is 0 for 79.3% of rows and looks unreliable. boughtInLastMonth is a coarse badge (50, 100, 200 ...), present for 35.7% of rows and only 2% of cell-phone accessories. The Cell Phones & Accessories category is thin (3,444 rows). Marketplace prices include large brands as well as small importers.

### retail-B2 · Amazon Products 2023 - list-price markdown frequency and depth (own computation)

- 核验：已更正（下面是更正后的说法）
- 结论：All quantitative parameters stand except the parenthetical: it is not true that all rows with listPrice > 0 have listPrice > price. Of 345,834 rows with listPrice > 0, 345,155 have listPrice > price, 228 have listPrice = price and 451 have listPrice < price (0.2% exceptions). Recomputed shares with listPrice > 0: all items 24.2%, apparel 25.4%, cell-phone accessories 37.9%, electronics accessories 22.8%. Depth p25/p50/p75: all 0.10/0.17/0.29; apparel 0.12/0.20/0.33; cell 0.115/0.20/0.32; women's shoes 0.15/0.27/0.38. Slope of ln(boughtInLastMonth) on ln(price): apparel -0.37.
- 核验者备注：The correction is immaterial to the parameters (about 0.25 probability of a visible markdown, median depth 16-20%). Toy figures depend on the unreproducible 25-category list: with the 25 unambiguous toy categories I get 26.2% with a list price, depth 0.095/0.16/0.26, slope -0.07 (claimed 25.8%, 0.10/0.16/0.26, -0.02). Licence ODC-By confirmed on Kaggle.
- 来源：Own computation on amazon_products.csv from the asaniczka Kaggle dataset — https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products
- 许可：ODC Attribution License (ODC-By) as labelled on Kaggle; same caveat as B1.
- 在模拟器里的用法：Probability that a rival listing is on a visible discount at a given time (about 0.25) and the discount depth distribution (median 16-20%, upper quartile about 30%).
- 局限：Snapshot in one month (September, outside peak season). Amazon list prices can be inflated reference prices, so depth overstates true markdown from the usual selling price. Says nothing about how long a discount lasts.

### retail-C1 · PromptCloud Amazon Product Dataset 2020 - price x shipping weight joint distribution (own computation)

- 核验：已更正（下面是更正后的说法）
- 结论：Every statistic in the claim reproduces (10,002 rows; price 95.1%, weight 88.6%, both 84.6%, List Price 0%, Product Dimensions 4.8%; Toys & Games 6,662 rows, price 6.49/9.99/15.67/26.59/51.66, weight 0.25/0.68/1.51/3.40 lb, corr 0.65, price per lb 13.0/25.0/52.4; Clothing 512 priced, 13.06/20.72/31.20, weight p50 0.80 lb, 34.0 USD/lb, corr 0.61). But the slope 0.38 (0.39 clothing) is the regression of ln PRICE on ln WEIGHT. To draw ln weight given ln price, as the proposed use says, the slope is 1.12 for toys and 0.95 for clothing (or use the correlation 0.65 / 0.61 with the two marginal sds).
- 核验者备注：Kaggle licence field CC0: Public Domain confirmed. The card says 697,053 records for the full set and dates 1-31 Jan 2020, as claimed; the card text also says 'This dataset contains 30K records', which is wrong for this file (the file name says 10k and it has 10,002 rows). Is Amazon Seller = Y for 9,723 rows.
- 来源：Kaggle: PromptCloud, Amazon Product Dataset 2020; own computation — https://www.kaggle.com/datasets/promptcloud/amazon-product-dataset-2020
- 许可：Kaggle licence field: CC0: Public Domain. Publish fitted parameters: yes. Redistribute data: yes per CC0 label. Commercial use: yes per CC0 label. Same scraped-source caveat as B1.
- 在模拟器里的用法：Most permissive source for the joint price x shipping-weight distribution of toys: draw ln weight given ln price (slope 0.38, correlation 0.65), then compute freight and fulfilment cost from weight. Retail value density (about 25 USD per lb for toys, 34 for apparel) is a sanity bound for landed-cost assumptions.
- 局限：January 2020 prices. Sample is two-thirds toys; clothing cell is small; no cell-phone accessories. Shipping weight includes packaging. No ratings, no list price in this sample.

### retail-C2 · PromptCloud Walmart Product Details 2020 (own computation)

- 核验：已确认
- 结论：Kaggle sample of 30,000 walmart.com product pages, crawled Jan-Mar 2020 (card says full set 370,322). Fields: List Price, Sale Price, Brand, Category, Package Size, Available. List and Sale Price present for 98.9%. Sale price below list price in 4.3% of rows; depth p25 / p50 / p75 = 0.14 / 0.23 / 0.36. Category mix is dominated by Sports & Outdoors (9,739), Food, Health; our categories are thin: Toys n=845 (USD p25 / p50 / p75 = 15.29 / 33.77 / 95.05), Clothing n=386 (15.99 / 27.95 / 59.98), Electronics n=49.
- 来源：Kaggle: PromptCloud, Walmart Product Details 2020; own computation — https://www.kaggle.com/datasets/promptcloud/walmart-product-details-2020
- 许可：Kaggle licence field: CC0: Public Domain. Publish parameters: yes. Redistribute: yes per label. Commercial use: yes per label. Scraped-source caveat as B1.
- 在模拟器里的用法：Low-weight cross-check only: share of items on rollback at a large everyday-low-price retailer (about 4%).
- 局限：Category sampling is unbalanced and the toys cell is skewed to large items (ride-ons, playsets), so its median is not comparable with Amazon. No weights in parseable form.

### retail-D1 · M5 Forecasting (Walmart) - content and licence

- 核验：已确认
- 结论：3,049 products in 3 categories (Hobbies, Foods, Household) and 7 departments, sold in 10 stores in CA, TX and WI; daily unit sales from 2011-01-29 to 2016-06-19 (1,969 days). Selling prices are given per store-item-week as the average over the seven days; a missing price means the item was not sold that week. Kaggle rules list data access as competition, academic and non-commercial use only and forbid redistributing the data to non-participants.
- 来源：Makridakis, Spiliotis, Assimakopoulos, The M5 Accuracy competition: Results, findings and conclusions (section 3.2); Kaggle competition rules, section 7 — https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules
- 许可：Kaggle competition rules: non-commercial purposes only (competition, forums, academic research, education); no transmitting, publishing or redistributing the data. Publish fitted parameters: plausible for academic or non-commercial work, not stated explicitly. Redistribute data: no. Commercial use: no.
- 在模拟器里的用法：Do not embed. If the benchmark is non-commercial research, use only as an everyday-low-price reference for price stickiness (D2).
- 局限：Physical Walmart stores, 2011-2016, item identities anonymised (HOBBIES_1_001 etc.), no product attributes. Weekly averaging hides short promotions.

### retail-D2 · M5 sell_prices - Hobbies price levels and change frequency (own computation on a mirror)

- 核验：已确认
- 结论：sell_prices.csv has 6,841,121 rows (store_id, item_id, wm_yr_wk, sell_price), 30,490 store-item series. Item median price USD (min / p10 / p25 / p50 / p75 / p90 / max): Hobbies (565 items) 0.23 / 0.70 / 1.88 / 3.97 / 7.97 / 12.86 / 29.97; Hobbies_1 (416 items) median 4.97; Hobbies_2 (149 items) median 2.47; Household (1,047) median 4.94; Foods (1,437) median 2.78. Weekly probability that a store-item price differs from the previous week: Hobbies 0.74%, Household 0.76%, Foods 1.62%; median absolute log change about 0.08-0.10. Weeks priced 5% or more below the local modal price: 0.13% Hobbies, 0.51% Foods. For the same Hobbies item and week, 73% of cases show identical prices across the 10 stores.
- 来源：Own computation on sell_prices.csv taken from the Nixtla GitHub mirror of the M5 files (Kaggle download needs a logged-in account) — https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip
- 许可：Same as D1 (non-commercial, no redistribution). The mirror states no separate licence.
- 在模拟器里的用法：Lower bound on how often a large EDLP rival changes price (under 1% of weeks) and evidence that such a chain prices almost uniformly across outlets. The Hobbies price level (median about 4 USD) is too low to anchor an online toys/gifts seller.
- 局限：Data file read from a third-party mirror, not from Kaggle; I verified only that row counts and item counts match the paper (3,049 items, 10 stores). Sale detection rule (5% below 13-week modal price) is my own definition.

### retail-E1 · Olist Brazilian E-Commerce - price, freight, weight (own computation)

- 核验：已确认
- 结论：About 100k orders 2016-2018 from Olist marketplace sellers in Brazil. olist_order_items has price and freight_value per item (freight is computed from the item's measures and weight; if an order has several items it is split between them); olist_products has product_weight_g, length, height, width in cm and a category name. Own computation: 112,650 item lines, 32,951 products, 3,095 sellers; price never missing; weight missing for 2 products, category for 610. All item lines, BRL: price p25 / p50 / p75 = 39.90 / 74.99 / 134.90; freight p25 / p50 / p75 = 13.08 / 16.26 / 21.15; median freight-to-price ratio 0.23. Product-level medians (price p25 / p50 / p75 BRL; median freight; median weight g): toys 49.9 / 89.9 / 150.0; 15.9; 700. Telephony 20.0 / 28.0 / 53.7; 14.9; 200 (freight/price 0.44). Electronics 18.3 / 36.0 / 100.0; 15.3; 250. Fashion bags and accessories 29.9 / 46.6 / 80.0; 15.1; 200. Men's clothing 38.5 / 65.0 / 131.0; 15.7; 500 (n=95). corr(ln price, ln weight) 0.52 (slope 0.39); corr(ln freight, ln weight) 0.54 (slope 0.22). Only 3.7% of products are sold by 2 or more sellers; for those, CV of seller-median price p50 0.048, p75 0.100, p90 0.173. 57.5% of product-seller pairs with 5+ sales show more than one distinct price.
- 来源：Kaggle: Olist, Brazilian E-Commerce Public Dataset by Olist; own computation on olist_order_items_dataset.csv, olist_products_dataset.csv — https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
- 许可：Kaggle licence field: CC BY-NC-SA 4.0. Publish fitted parameters: yes for non-commercial work with attribution (share-alike may attach to adapted material). Redistribute data: yes, non-commercially, same licence. Commercial use: no.
- 在模拟器里的用法：Shape evidence rather than level: shipping charge as a share of item price by category (0.2-0.45, highest for cheap light phone accessories), freight-weight elasticity (0.22), and small-seller price variation over time. Real transactions by small marketplace sellers, which is the closest match to the simulated firm type.
- 局限：Brazil, BRL, 2016-2018; domestic freight, not import freight; price levels are not transferable to the US. Apparel cells are small. Non-commercial licence.

### retail-F1 · UCI Online Retail II - unit prices of a giftware seller (own computation)

- 核验：已更正（下面是更正后的说法）
- 结论：All figures reproduce except the toy subset and the citation year. Descriptions matching toy/game/doll/puzzle give 98 stock codes (not 142) with product-median unit price p25/p50/p75 = 1.25 / 2.95 / 3.75 GBP (not 1.10 / 2.09 / 3.75). UCI's own citation is Chen, D. (2012), DOI 10.24432/C5CG6D; the dataset was donated on 20 Sep 2019.
- 核验者备注：Recomputed on online_retail_II.xlsx: 1,067,371 lines (525,461 + 541,910), 2009-12-01 to 2011-12-09, columns Invoice, StockCode, Description, Quantity, InvoiceDate, Price, Customer ID, Country (the UCI web page still lists the older names InvoiceNo, UnitPrice, CustomerID). 19,494 cancellations, 6,207 lines with price <= 0, 4,793 non-product lines (claimed 4,794), 4,877 stock codes. Product-median price 0.65/1.25/2.12/4.25/8.25/11.95/26.26, ln-mean 0.82, ln-sd 1.02; unit-weighted median 1.25; UK revenue share 85.7%; products with 20+ lines: median 5 distinct prices, median modal share 71%. Licence CC BY 4.0 confirmed on the UCI page; page states many customers are wholesalers. 4,877 counts StockCode case-sensitively; upper-casing merges them to 4,707.
- 来源：UCI Machine Learning Repository, Online Retail II (Chen, 2019); own computation on online_retail_II.xlsx — https://archive.ics.uci.edu/dataset/502/online+retail+ii
- 许可：UCI page: Creative Commons Attribution 4.0 International (CC BY 4.0). Publish parameters: yes. Redistribute: yes with attribution. Commercial use: yes.
- 在模拟器里的用法：Permissively licensed evidence on the SHAPE of a small gift seller's catalogue (very wide log-price spread, ln-sd about 1.0, many items under 5 GBP) and on quantity-tier pricing. Possible proxy for wholesale-like unit prices of small gift items.
- 局限：UK, GBP, 2009-2011; prices are largely wholesale/trade prices, far below consumer retail levels in B1, so do not use as a retail level anchor. No category field; no cost.

### retail-G1 · REES46 multi-category store and electronics/cosmetics event datasets

- 核验：已确认
- 结论：Multi-category store: user events Oct 2019 to Apr 2020 (card subtitle: 285 million events; 14.7 GB on Kaggle plus monthly gz archives at data.rees46.com). Electronics store: Oct 2019 to Feb 2020, about 900K events. Cosmetics shop: about 20M events. Same schema: event_time, event_type (view, cart, remove_from_cart, purchase), product_id, category_id, category_code, brand, price, user_id, user_session. The cards do not state the country or currency. Own computation on the first 1,010,209 events of 2019-Oct (1 Oct 2019): price missing or zero 0.16%; category_code empty for 31.8% of events and 50.4% of the 63,225 distinct products; brand empty 14.8%. Product-level price quantiles in the unstated currency (p25 / p50 / p75): kids.toys 12.87 / 22.21 / 36.01 (n=594); apparel 51.22 / 77.86 / 110.43 (n=4,054, more than half shoes); electronics.telephone 16.14 / 23.01 / 33.54 (n=291); electronics.audio.headphone 14.91 / 38.30 / 90.79; all products 35.81 / 87.57 / 213.65. Stated terms: "You can use this dataset for free. Just mention the source of it" (REES46 Kaggle card).
- 来源：Kaggle: Michael Kechinov / REES46, eCommerce behavior data from multi category store; own computation on a 42 MB prefix of 2019-Oct.csv.gz — https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store
- 许可：Kaggle licence field: Data files (c) Original Authors, plus the free-use-with-attribution sentence quoted in the claim. Publish fitted parameters: yes with attribution (my reading). Redistribute data: not stated. Commercial use: not stated.
- 在模拟器里的用法：Better suited to demand-side calibration (view-to-cart-to-purchase rates by price) than to price levels. Price levels only as a loose cross-check.
- 局限：Currency and country undocumented, so levels cannot be converted. Half of products have no category label and the doc says accessories are the ones typically left unlabelled, which is exactly our third category. Prefix sample covers one day.

### retail-H1 · UK ONS CPI price quotes - official price LEVELS by item type (own computation, Oct 2026)

- 核验：已确认
- 结论：ONS publishes monthly CSVs of the individual price quotes behind the CPI (excluding COICOP divisions 1 and 2 from 2026), with PRICE in GBP, a consumption-segment description, region, shop type (multiple with 10+ outlets, independent) and an indicator for sale price or recovery from sale. October 2026 file: 93,554 quotes, 391 items. Own computation, GBP p10 / p25 / p50 / p75 / p90: mobile phone accessory 7.47 / 9.99 / 14.99 / 39.00 / 49.00 (n=359); headphones/earphones 7.98 / 14.98 / 25.00 / 59.99 / 199.00; child's soft toy 5.00 / 6.99 / 10.00 / 12.99 / 19.99; child's plastic doll 7.50 / 8.99 / 10.00 / 12.99 / 16.00; boxed board game 15.50 / 17.99 / 20.00 / 24.99 / 24.99; construction toy 9.00 / 11.99 / 17.99 / 20.00 / 24.98; card game 5.99 / 5.99 / 7.99 / 12.00 / 14.99; preschool activity toy 5.99 / 7.99 / 10.00 / 15.00 / 22.00; men's short-sleeved T-shirt 4.00 / 5.00 / 10.00 / 25.00 / 45.00; women's basic T-shirt 3.00 / 4.00 / 6.00 / 15.99 / 32.00; women's dress 12.00 / 18.00 / 29.99 / 65.00 / 89.00; men's jeans 14.00 / 17.00 / 28.00 / 75.00 / 100.00; women's leggings 4.00 / 6.00 / 10.00 / 14.00 / 20.00. Within-item coefficient of variation across outlets is about 1.0-1.6 for generic clothing items and 0.3-0.6 for toy items.
- 来源：ONS, Consumer price inflation consumption segment indices and price quotes (price quotes October 2026 and glossary); own computation — https://www.ons.gov.uk/economy/inflationandpriceindices/datasets/consumerpriceindicescpiandretailpricesindexrpiitemindicesandpricequotes
- 许可：Open Government Licence v3.0 (page footer). ONS notes the files are for research purposes and are not accredited official statistics. Publish parameters: yes. Redistribute: yes with attribution under OGL. Commercial use: yes under OGL.
- 在模拟器里的用法：The only official source found with price levels (not indices) for toys, clothing and phone accessories. Use as an independent cross-check of tier structure (cheap / mid / premium spread within an item type) and to justify wide within-category dispersion for apparel.
- 局限：UK, GBP, VAT-inclusive, mostly physical outlets. Item definitions are generic (any brand), so within-item dispersion mixes quality tiers and is not rival-price dispersion for an identical product. Needs a GBP-USD conversion and a VAT adjustment before comparing with US levels.

### retail-H2 · UK ONS CPI price quotes - monthly price-change frequency and sale incidence (own computation, Aug-Oct 2026)

- 核验：已更正（下面是更正后的说法）
- 结论：Using the same matching key and exclusions on the Aug, Sep and Oct 2026 files: toys and games defined as COICOP 09.3.1 (18 items, n=4,729 matched quote-months) have a monthly price-change probability of 17.9% (up 8.5, down 9.5), median absolute log change 0.20, and new-sale depth p25/p50/p75 = 0.20 / 0.25 / 0.33. The claimed 15.4% (n=6,565) is approximately reproduced only if sports and outdoor equipment (COICOP 09.3.2: footballs, fishing rods, barbecues, hand weights etc.) is pooled with toys: 15.5%, up 7.8, down 7.7, n=6,630. Other groups reproduce: clothing 12.8% (up 3.6, down 9.2; n=27,768), footwear 12.3%, mobile phone accessory 19.0% (n=621), headphones/USB/SD 26.4%; median absolute log change 0.22 / 0.11 / 0.19 / 0.14; new-sale depth clothing 0.17/0.20/0.20, footwear 0.10/0.20/0.30. Share of quotes flagged S depends on the denominator: toys 9.0% of all quotes or 11.0% of priced quotes; clothing 7.3-7.8%; footwear 9.2-10.3%; phone accessory 3.6-3.9%; headphones/USB/SD 8.9-10.7%.
- 核验者备注：For a toy-only simulator parameter use about 18% per month and a median promotion depth of 25%, not 15.4% and 20%. The overall range quoted for use (13-19% per month, 8-10% of time on promotion) still holds. Phone accessory sale depth rests on only 22 new-sale events. Licence OGL v3.0 confirmed.
- 来源：Own computation on ONS price quote files for August, September and October 2026; indicator codes from the ONS glossary file — https://www.ons.gov.uk/economy/inflationandpriceindices/datasets/consumerpriceindicescpiandretailpricesindexrpiitemindicesandpricequotes
- 许可：Open Government Licence v3.0. Publish parameters: yes. Redistribute: yes with attribution. Commercial use: yes.
- 在模拟器里的用法：Calibrate rivals' price-change hazard (about 13-19% per month for these goods, including sales), the share of time on promotion (about 8-10%), and promotion depth (centred on 20% off).
- 局限：Monthly snapshots miss within-month changes; UK physical retail, autumn months only (no January or Black Friday effect); online-only sellers reprice more often, so treat as a lower bound for marketplace rivals. Quote matching key is my construction because the file has no persistent quote id.

### retail-I1 · BLS average price data - coverage

- 核验：已确认
- 结论：BLS publishes US average prices (levels) only for food (approximately 70 items at US level), energy (utility gas, fuel oil, electricity, gasoline, diesel) and a few alcoholic beverages. It does not publish average prices for services or durable goods; the fact sheet names apparel and electronics as examples and gives product differentiation as the reason. Toys are not covered.
- 来源：BLS, CPI Factsheet: Average Price Data — https://www.bls.gov/cpi/factsheets/average-prices.htm
- 许可：US government work; not relevant because the series do not cover these goods.
- 在模拟器里的用法：None for levels. Confirms that US official statistics supply only indices for toys, apparel and electronics accessories, so levels must come from product-level datasets.
- 局限：Not applicable.

### retail-J1 · Datafiniti Electronic Products and Pricing Data - cross-merchant spread and sale flags, US (own computation)

- 核验：已确认
- 结论：Kaggle sample with 14,592 price rows for 1,245 electronics products; fields include prices.amountMin, prices.amountMax, prices.condition, prices.currency, prices.dateSeen, prices.isSale, prices.merchant, prices.shipping, brand, categories, weight. 99% of rows are USD; dateSeen spans 2014-05 to 2018-07; merchants are Bestbuy.com (4,461 rows), B&H (2,744), Walmart.com (1,395), Amazon (446) and third-party/eBay sellers (5,494). Own computation on New-condition USD rows: product median price p25 / p50 / p75 = 77 / 166 / 389 USD. For the 826 products listed by 3 or more merchants (median 5), the cross-merchant CV of merchant-median price is p25 0.067, p50 0.114, p75 0.192, p90 0.308, and the gap between the median and the cheapest merchant is p25 0.055, p50 0.132, p75 0.232 of the median. 24.5% of price rows are flagged isSale; for 958 product-merchant pairs observed both on and off sale the depth is p25 0.10, p50 0.16, p75 0.25.
- 来源：Kaggle: Datafiniti, Electronic Products and Pricing Data; own computation — https://www.kaggle.com/datasets/datafiniti/electronic-products-prices
- 许可：Kaggle licence field: CC BY-NC-SA 4.0. Publish fitted parameters: yes for non-commercial work with attribution. Redistribute: yes non-commercially under the same licence. Commercial use: no.
- 在模拟器里的用法：Calibrate the spread of rival prices around the market level for an identical electronics product (sd of log price about 0.10-0.15 across sellers; cheapest rival about 13% below the median) and sale depth (median 16%).
- 局限：Mostly mid-priced branded electronics (speakers, TVs, cameras), not 10-20 USD accessories; prices pooled over 2014-2018, so some dispersion is time variation; shipping not netted out. Non-commercial licence.

### retail-J2 · PromptCloud Toy Products on Amazon - cross-seller spread for the same toy (own computation)

- 核验：已确认
- 结论：10,000 toy product pages with price, number_of_reviews, average_review_rating, category path and a sellers field listing each marketplace seller's name and price. The card says the data comes from Amazon.com, but prices are in pounds sterling and the first seller is Amazon.co.uk. Price present for 85.7%: GBP p10 / p25 / p50 / p75 / p90 = 2.18 / 4.99 / 10.62 / 19.99 / 39.99. Seller offers parsed for 69.2% of products; for the 3,981 products with 3 or more offers (median 6), after dropping offers outside one-third to three times the median: CV of seller prices p25 0.126, p50 0.216, p75 0.358, p90 0.484; gap between the median and the cheapest seller p25 0.124, p50 0.241, p75 0.376 of the median.
- 来源：Kaggle: PromptCloud, Toy Products on Amazon (updated 2017); own computation — https://www.kaggle.com/datasets/PromptCloudHQ/toy-products-on-amazon
- 许可：Kaggle licence field: CC BY-SA 4.0. Publish parameters: yes with attribution. Redistribute: yes with attribution, share-alike. Commercial use: allowed by CC BY-SA; derived data may need to carry the same licence. Scraped-source caveat as B1.
- 在模拟器里的用法：Upper-range calibration of rival price dispersion for an identical toy on a marketplace (sd of log price roughly 0.2-0.3 across sellers), and the number of competing sellers per listing (median 6 among multi-seller items).
- 局限：UK marketplace, about 2016-2017, GBP. Seller prices exclude shipping, and marketplace offers often trade a low item price for a high shipping fee, so item-price dispersion overstates delivered-price dispersion. Includes collectible and out-of-print items with extreme asks.

### retail-J3 · WDC Products (Web Data Commons) - prices at independent web shops for the same product (own computation)

- 核验：已确认
- 结论：Product-matching benchmark built from schema.org offers in the 2020 Common Crawl: 11,715 offers for 2,162 product entities from 3,259 e-shops; each offer has title, description, price, priceCurrency, brand and a cluster id; documented density is price 93%, priceCurrency 90%. Own computation on the 80multi file set (6,056 distinct offers): price non-null 93.2%; currencies USD 1,254, EUR 1,194, GBP 839, AUD 548. USD offers: 537 clusters, cluster median price p25 / p50 / p75 = 39 / 101 / 276 USD. For 133 clusters with 3 or more USD offers (after trimming offers outside one-third to three times the median): CV p25 0.032, p50 0.082, p75 0.132, p90 0.239; gap between median and cheapest offer p50 0.075, p75 0.150.
- 来源：Web Data Commons, WDC Products: A Multi-Dimensional Entity Matching Benchmark; own computation on 80multi.zip — https://webdatacommons.org/largescaleproductcorpus/wdc-products/
- 许可：Not stated on the page. Publish parameters: not stated. Redistribute: not stated. Commercial use: not stated.
- 在模拟器里的用法：The only source found for own-website shops rather than marketplaces: supports a tighter rival spread for identical products across independent stores (sd of log price about 0.08-0.13).
- 局限：Small (133 usable clusters), skewed to computer parts and electronics, 2020 crawl, offers not time-aligned, noisy price strings. The full corpus (4.3 GB) was not downloaded.

### retail-K1 · Mercari Price Suggestion Challenge - not usable

- 核验：已确认
- 结论：About 1.5M US second-hand marketplace listings with name, item_condition_id, category_name, brand_name, price (sold price, USD), shipping flag and description; data files total 430.52 MB. The competition-specific rules restrict the data to use for the purposes of the competition only and forbid redistribution; the Kaggle data page lists the licence as subject to competition rules.
- 来源：Kaggle, Mercari Price Suggestion Challenge: Data and Rules pages — https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/rules
- 许可：Competition rules: use only for the competition; no redistribution. Publish parameters: no clear permission. Redistribute: no. Commercial use: no.
- 在模拟器里的用法：Do not use.
- 局限：Consumer-to-consumer second-hand prices, 2017. Data not downloaded, so no statistics computed.

### retail-K2 · Best Buy developer API - terms block dataset building

- 核验：已确认
- 结论：The API terms allow caching content only temporarily, for no more than 72 hours; prohibit creating derivative works or distributing the content; prohibit use for the benefit of third parties such as other retailers or for analysing Best Buy pricing; and require attribution.
- 来源：Best Buy Developer API legal terms — https://developer.bestbuy.com/legal
- 许可：Proprietary API terms. Publish parameters: not permitted on my reading (pricing analysis and derivative works are excluded). Redistribute: no. Commercial use: only in connection with selling Best Buy products.
- 在模拟器里的用法：Do not use as a calibration source.
- 局限：The legal page does not list Products API fields; I did not verify regularPrice / salePrice / shippingWeight field names in primary documentation.

### retail-K3 · Billion Prices Project public datasets (Cavallo) - academic use only

- 核验：已确认
- 结论：The BPP site lists Harvard Dataverse deposits including: online-offline price comparison for 56 multi-channel retailers in 10 countries, 2014-2016 (doi:10.7910/DVN/XXOUHF, 14 MB and 6 MB zips); daily scraped prices for Latin American and four US retailers, 2007-2010 (doi:10.7910/DVN/IAH6Z6, US files 0.5-1 GB each); and online prices for 94,511 goods at two large US multi-channel retailers with country of origin and HS codes, 2017-2020 (doi:10.7910/DVN/JV7FCH, 153 MB zip). The Dataverse terms for XXOUHF and JV7FCH limit use to academic research and publications, prohibit commercial use or development of commercial products, and prohibit identifying the retailers; downloading constitutes acceptance.
- 来源：The Billion Prices Project datasets page; Harvard Dataverse dataset metadata (terms of use) via the Dataverse API — https://www.thebillionpricesproject.com/datasets/
- 许可：Custom Dataverse agreement: academic research and publications only; no commercial use. Publish parameters: yes in academic publications. Redistribute: not granted. Commercial use: no.
- 在模拟器里的用法：If the benchmark is purely academic, JV7FCH is the most relevant deposit (US retail prices linked to HS code and China origin, usable for retail price by HS line and for pass-through) and IAH6Z6 gives daily price-change frequency for US online retailers. Needs an explicit decision to accept the agreement.
- 局限：I read only metadata and terms; no data files were downloaded because downloading accepts the agreement, so field lists, category coverage and statistics are unverified. Retailer names are masked.

### retail-L1 · Wish 'summer' products 2020 - cross-border low-price tier (own computation)

- 核验：已确认
- 结论：1,573 Wish listings returned for the search term summer, crawled Aug 2020 with French locale; fields include price, retail_price, currency_buyer (all EUR), units_sold, rating, rating_count, shipping_option_price, origin_country, merchant rating. 96% of listings originate in China. Price EUR p10 / p25 / p50 / p75 / p90 = 3.73 / 5.81 / 8.00 / 11.00 / 13.00; shipping option price p25 / p50 / p75 = 2 / 2 / 3 EUR; units_sold p25 / p50 / p75 = 100 / 1,000 / 5,000. retail_price exceeds price for 52.2% of listings; among those the stated discount is p25 0.35, p50 0.71, p75 0.84.
- 来源：Kaggle: Jeffrey Mvutu Mabilama, Sales of summer clothes in E-commerce Wish; own computation — https://www.kaggle.com/datasets/jmmvutu/summer-products-and-sales-in-ecommerce-wish
- 许可：Kaggle licence field: Attribution 4.0 International (CC BY 4.0). Publish parameters: yes. Redistribute: yes with attribution. Commercial use: yes. Scraped-source caveat as B1.
- 在模拟器里的用法：Price point of direct-from-China rivals for light apparel and accessories (about 8 EUR plus 2 EUR shipping), useful as the low-price fringe competitor tier and as a loose ceiling on factory-gate cost for comparable items.
- 局限：One search term, one month, EUR prices shown to a French buyer; reference prices on Wish are heavily inflated so the 71% median discount is not a real markdown. Small sample.

### 这个方向没找到可靠来源的

- No official US statistic with price LEVELS for toys, apparel or electronics accessories: BLS average price data excludes them; only CPI indices exist. The UK ONS price quotes are the nearest official substitute (wrong country and currency).
- No dataset in this angle contains cost, wholesale price, import unit value or margin next to retail price, so item (3) landed cost relative to retail is not answered here.
- Amazon Reviews 2023: no licence or terms of use found on the project page, the Hugging Face card or the arXiv abstract page; no documented price coverage or price summary statistics (the figures given are from my own 32-40 MB samples per category, not the full files).
- No openly licensed dataset of prices at US independent or own-store (Shopify-type) sellers in these categories. WDC Products is the closest, but it is small, skewed to electronics, and its page states no licence. The 4.3 GB WDC PDC2020-C corpus was not examined.
- No openly licensed price HISTORY (daily or weekly series per product) for US e-commerce in toys, apparel or phone accessories. Candidates are restricted: Billion Prices Project files (academic only, not downloaded), M5 (non-commercial, physical stores). Change frequency therefore rests on UK ONS monthly quotes and M5.
- No open Etsy listing-price dataset found (one search returned only paid scraping services); Etsy API terms were not checked.
- REES46: country and currency of the multi-category, electronics and cosmetics stores are not documented, so price levels cannot be converted; the electronics-store and cosmetics files were checked from their cards only, not sampled.
- M5 sell_prices statistics were computed from a third-party GitHub mirror because the Kaggle competition files require a logged-in account; the Kaggle data page text itself could not be fetched without JavaScript, so the file description comes from the organisers' paper.
- Kaggle uploads of scraped Amazon, Walmart and Wish pages carry uploader-declared licences (ODC-By, CC0, CC BY, CC BY-SA). Whether those licences are effective against the source sites' terms was not resolved.
- Cell-phone accessory coverage is thin in the permissively licensed sources (3,444 rows in the Amazon 2023 listing file; none in the CC0 Amazon 2020 sample), so cable and charger tiers rest mainly on the unlicensed Amazon Reviews 2023 sample.
- Cross-seller dispersion figures do not net out shipping fees (marketplace offers) and pool observations over time (Datafiniti), so they are upper bounds for same-day delivered-price dispersion. No source found with same-day delivered prices from multiple US sellers of an identical toy, garment or phone accessory.
- Mercari and Billion Prices Project data were not downloaded (licence restrictions), so no statistics were computed from them. Best Buy Products API field list was not verified.
- No inflation adjustment or currency conversion was applied; BRL, GBP and EUR figures are reported as found, and 2020-2023 USD figures are nominal.

---

## 二、成本水平（进口单价、毛利率、成本漂移）

### cost-C1 · USITC DataWeb: access and content

- 核验：已确认
- 结论：DataWeb is free and its web query form works without login. The USITC FAQ says: "Most queries can be performed without logging in. To save queries, share queries, or use the API, you must have an account." Accounts use Login.gov. The form (v5.1.27, used 22 Nov 2026) offers Customs Value, First and Second Unit of Quantity, Landed Duty-Paid Value, Dutiable Value and Calculated Duties; Annual, Quarterly or Monthly aggregation; individual countries; and 10-digit HTS codes. DataWeb no longer computes unit values; users must compute their own and watch for redacted quantities. Limits: 10,000 rows in browser, 300,000 in Excel download. Data are loaded about three business days after each Census monthly release; Census revises the prior three years each June.
- 来源：USITC DataWeb FAQs and DataWeb query form — https://www.usitc.gov/faq_subsection/querying_and_downloading_data
- 许可：No licence statement on the pages opened. FAQ says the data "are not a USITC work product, but rather are data published by the U.S. Department of Commerce" and suggests a citation to DataWeb and Census. Publishing fitted parameters: no restriction stated. Redistribution of data: not stated. Commercial use: not stated.
- 在模拟器里的用法：Primary free source for cost anchors: pull customs value, quantity, landed duty-paid value and calculated duties by HTS10 x country x month, then compute unit cost and its drift.
- 局限：Unit values are averages over all importers and all goods inside an HTS10 line. Quantities can be suppressed by Census without a flag, which biases unit values upward. The API needs an account; the web form must be driven by hand.

### cost-C2 · Census trade data: API, bulk files, USA Trade Online

- 核验：已确认
- 结论：The Census trade API (api.census.gov/data/timeseries/intltrade/imports/hs) now requires a key: my keyless call was redirected to missing_key.html, and the developer page says "All data queries to the Census Data API now require an API key." Census bulk files are free: the data products page says products previously sold by subscription are now available at no cost. The monthly import file (IMDByymm.ZIP) carries HTSUSA code, country of origin, quantity, customs value, CIF value, import charges, dutiable value and calculated duty; IMDB2512.ZIP exists and is 292,255,561 bytes. USA Trade Online district data has all commodities at 10-digit HS by country with value, quantity and unit price, monthly from 2003.
- 来源：US Census Bureau: Foreign Trade data products page; developer page; USA Trade Online catalog page — https://www.census.gov/foreign-trade/data/dataproducts.html
- 许可：API terms require the notice "This product uses the Census Bureau Data API but is not endorsed or certified by the Census Bureau." Redistribution and commercial use: not stated on the pages opened. Citation page asks users to cite the Census Bureau as source of the original data. Publishing fitted parameters: no restriction stated.
- 在模拟器里的用法：Bulk IMDB files are the reproducible route to a full HTS10 x country x month cost panel (level, dispersion across countries and months, tariff share).
- 局限：I did not download the 292 MB file (needs user approval) or request an API key. That USA Trade Online needs a free account was seen only in library catalogue snippets, not on a Census page.

### cost-C3 · Census definitions for cost components

- 核验：已确认
- 结论：Customs value is the value appraised by CBP, generally the price paid for goods sold for export to the US, excluding US import duties and transport charges. CIF value is customs value plus import charges (freight, insurance and other charges to the first US port), still excluding duties. Calculated duty is an estimate and may not equal duty paid. Quantity is available only at the 10-digit level. Low-valued import shipments ($2,000 or less for most, $250 for some) are estimated rather than compiled from filings, and are about 1% of monthly import value.
- 来源：US Census Bureau, Foreign Trade definitions — https://www.census.gov/foreign-trade/reference/definitions/index.html
- 在模拟器里的用法：Defines the cost stack: landed unit cost = customs value per unit + import charges + duty. Use landed duty-paid value divided by quantity directly.
- 局限：Read through a page summariser, not verbatim. Excludes inland US freight, fulfilment, payment and marketing costs. Small parcels sent direct to consumers are outside HTS10 detail, so rival cross-border sellers are not represented.

### cost-C4 · HTS lines, quantity units and base duty rates

- 核验：已确认
- 结论：From the USITC HTS search service: 9503.00.00 toys, general rate Free, unit No., with statistical lines .11/.13 (inflatable balls and balloons), .71 (under 3 years), .73 (3 to 12 years), .90 (other). 6109.10.00 cotton T-shirts, 16.5%, units dozen and kg (.12 men's, .40 women's). 4202.32 pocket or handbag articles with plastic-sheeting or textile surface: .10.00 12.1c/kg + 4.6%; .20.00 20%; .91/.93/.99 17.6%. 3926.90.99 other plastic articles, 5.3% (.89 is the catch-all). 8544.42.20.00 telecom cables with connectors, Free; 8544.42.90 other, 2.6%. 8504.40.85.00 static converters for telecom apparatus, Free; 8504.40.95.10 power supplies up to 50 W, Free. No 10-digit line names phone cases.
- 来源：USITC Harmonized Tariff Schedule search (REST endpoint) — https://hts.usitc.gov/reststop/search?keyword=8504.40
- 在模拟器里的用法：Maps each synthetic product type to an HTS10 line for cost anchoring and gives the base duty parameter.
- 局限：General rates only; the extra China duties show up in calculated duties (C5-C9), not here. Phone-case classification on CBP's rulings site could not be read (see gaps).

### cost-C5 · Toys: import unit value and landed cost, China

- 核验：已确认
- 结论：DataWeb, imports for consumption from China. HTS 9503.00.00.73 (toys for ages 3-12): 2024 customs value $8,894,068,339 on 4,194,511,188 units = $2.12 per unit; landed duty-paid $2.27; calculated duty 0.0%; freight and insurance 7.0% of customs value. 2025: $1.77 customs, $2.25 landed, duty 21.2%. 9503.00.00.71 (under 3): $3.90 customs / $4.18 landed in 2024; $3.64 / $4.66 in 2025. 9503.00.00.90 (other): $2.12 / $2.26 in 2024; $1.69 / $2.17 in 2025. 9503.00.00.13 (balloons, balls): $0.19 / $0.21 in 2024. Comtrade HS 950300 cross-check, China 2024: $2.10 customs and $2.25 CIF per unit on 6.41 billion units; 2023: $2.20 / $2.35.
- 来源：USITC DataWeb query run 22 Nov 2026 (data as revised 20 Jun 2026); UN Comtrade public preview API — https://dataweb.usitc.gov/trade/search/Import/HTS
- 许可：See C1 (DataWeb) and C16 (Comtrade).
- 在模拟器里的用法：Centre of the landed-cost distribution for toys: about $2-4 per unit, with a low tier near $0.20 for novelty items. Use the 2024 to 2025 jump in duty share as a tariff shock scenario.
- 局限：Mean over every toy from a 10-cent trinket to a ride-on; no within-line dispersion. Bulk commercial shipments, so a small buyer pays more per unit. Two annual points only.

### cost-C6 · T-shirts: import unit value and landed cost

- 核验：已确认
- 结论：DataWeb, China. HTS 6109.10.00.12 (men's cotton T-shirts): 2024 customs value $90,989,220 on 4,196,056 dozen = $21.68 per dozen = $1.81 per piece; landed duty-paid $2.35 per piece; calculated duty 23.6%, freight and insurance 6.5% of customs value. 2025: $1.79 customs, $2.71 landed, duty 44.1%. 6109.10.00.40 (women's): $2.12 / $2.75 in 2024; $2.44 / $3.67 in 2025. 6109.10.00.04 (men's/boys' plain white): $2.81 / $3.51 in 2024. Comtrade HS 610910, 2024: China $1.55 customs and $1.64 CIF per piece (189.3 million pieces); all origins $1.96 / $2.03 (2,430 million pieces). HS 610990 (other fibres): China $2.07 / $2.25; all origins $2.45 / $2.54.
- 来源：USITC DataWeb query run 22 Nov 2026; UN Comtrade public preview API (reporter USA, 2023-2024) — https://dataweb.usitc.gov/trade/search/Import/HTS
- 许可：See C1 and C16.
- 在模拟器里的用法：Landed cost of a basic T-shirt: about $2.3-2.8 from China in 2024, $2.7-3.7 in 2025. The all-origin figure is the relevant one if the firm sources from other Asian countries.
- 局限：Basic knit T-shirts only, not the wider apparel range. China is a minor T-shirt source (189 million of 2,430 million pieces). Unit values hide quality tiers.

### cost-C7 · Phone-case proxies: import unit value and landed cost

- 核验：已确认
- 结论：DataWeb, China. HTS 4202.32.10.00 (pocket/handbag articles, reinforced or laminated plastics): 2024 $1.11 customs, $1.52 landed duty-paid, duty 30.5%; 2025 $0.88 / $1.39, duty 50.4%. 4202.32.93.00 (textile surface, man-made fibres): $1.01 / $1.49 in 2024; $0.93 / $1.59 in 2025 (duty 65.7%). 4202.32.20.00: $0.57 / $0.86 in 2024. 3926.90.99.89 (other plastic articles, catch-all): $0.19 / $0.23 in 2024 on 7.8 billion units; $0.19 / $0.27 in 2025. Freight and insurance are 6-7% of customs value for 4202.32 and about 10-12% for 3926.90.99.89.
- 来源：USITC DataWeb query run 22 Nov 2026 — https://dataweb.usitc.gov/trade/search/Import/HTS
- 许可：See C1.
- 在模拟器里的用法：Use 4202.32 lines ($0.9-1.6 landed) as the anchor for case-type accessories and treat 3926.90.99.89 ($0.2-0.3) as a lower bound only.
- 局限：Neither line is specific to phone cases; 4202.32 also covers wallets and similar. 3926.90.99.89 is an enormous basket and DataWeb warned its code changed during the period, so 2024 and 2025 are not comparable.

### cost-C8 · Cables and chargers: import unit value and landed cost

- 核验：已更正（下面是更正后的说法）
- 结论：Every figure matches my own DataWeb query except two details. (1) 8504.40.85.00 landed duty-paid unit value in 2024 is $9.23, not $9.24 ($420,557,445 / 45,541,385 units = $9.2346); its customs unit value $7.26 and duty 23.5% are right. (2) Freight and insurance of 3.6-4.6% of customs value holds for 8544.42.20.00, 8544.42.90.90 and both charger lines, but the extension-cord line 8544.42.90.10, which the claim also lists, is 5.8% in both years. Confirmed as stated: 8544.42.20.00 $3.92 / $4.86 (duty 20.4%) then $5.91 / $9.28 (53.2%); 8544.42.90.90 $3.09 / $3.94 (23.4%) then $2.74 / $4.35 (54.2%); 8544.42.90.10 $3.27 / $4.25 in 2024; 8504.40.85.00 2025 $10.32 / $15.70 (48.0%); 8504.40.95.10 $5.67 / $7.20 then $6.67 / $9.79 (43.0%); headphones 8518.30.20.00 $10.38 / $10.65 (duty 0) then $5.42 / $6.51 (17.1%), freight 2.7-2.9%.
- 核验者备注：The one-cent difference is a rounding slip and does not change any simulator anchor. Separately, the 'use_in_sim' text understates the 2025 jump: landed unit cost rose 91% for 8544.42.20.00 ($4.86 to $9.28), 70% and 36% for the two charger lines, and about 10% for the other cable lines, so the range is roughly 10-90%, not 10-70%.
- 来源：USITC DataWeb query run 22 Nov 2026 — https://dataweb.usitc.gov/trade/search/Import/HTS
- 许可：See C1.
- 在模拟器里的用法：Landed-cost anchors for electronics accessories: cables about $4-5, chargers about $7-9 in 2024; roughly 10-70% higher in 2025 once duties are included.
- 局限：Lines mix consumer USB cables with industrial harnesses and phone chargers with telecom power units, so consumer items are probably cheaper than the mean. Large composition shifts between years (charger units halved in 2025).

### cost-C9 · Landed-cost adders: freight and duty as share of customs value

- 核验：已更正（下面是更正后的说法）
- 结论：The stated ranges are exact for the principal lines but leave out lines the researcher's own claims C5, C6 and C8 include. Freight and insurance share of customs value, 2024: toys 6.9-7.0% for 9503.00.00.71/.73/.90, but 8.3% for .13 and 11.3% for .11 (inflatable balls and balloons); cotton T-shirts 6.5-6.7% for .12/.40, but 3.0% for .04; 4202.32 cases 6.4-7.6% for .10/.20/.91/.93 and 9.2% for .99; cables 3.7-4.3% for 8544.42.20.00 and .90.90, but 5.8% for extension cords .90.10; chargers 3.6-3.8%; headphones 2.7%. Calculated duties as a share of customs value, 2024 then 2025: toys 0.0% then 20.6-21.5% for the three main lines (17.4% for .13, 22.6% for .11); T-shirts 23.0-23.6% then 44.1% for .12/.40 (21.7% then 39.7% for .04); 4202.32 cases 30.5-43.3% then 50.4-66.4% for .10/.20/.93/.99 (24.4% then 59.5% for the cotton line .91); cables 20.4-23.4% then 53.2-54.2% (24.3% then 52.0% for extension cords); chargers 23.3-23.5% then 43.0-48.0%; headphones 0% then 17.1%. Comtrade CIF-to-customs ratios for China in 2024 are confirmed: toys 1.070, cotton T-shirts 1.063, cables 1.040, static converters 1.031.
- 核验者备注：Recomputed from my own DataWeb query as (landed duty-paid - customs value - calculated duties) / customs value; my transcribed rows sum to DataWeb's printed totals for all three value measures. For category-level simulator parameters use the wider ranges. Calculated duties are Census estimates and, per the DataWeb help text, exclude antidumping and countervailing duties.
- 来源：USITC DataWeb query run 22 Nov 2026; UN Comtrade public preview API — https://dataweb.usitc.gov/trade/search/Import/HTS
- 许可：See C1 and C16.
- 在模拟器里的用法：Model landed cost as customs unit value x (1 + freight share + duty share), with freight share by category (3-7%) and duty share as a regime variable that can jump.
- 局限：Annual averages for China only; 2025 mixes several tariff regimes within the year. Calculated duty is a Census estimate. Excludes US inland freight, warehousing and last-mile costs.

### cost-C10 · Retail gross margins by kind of business (ARTS)

- 核验：已确认
- 结论：Gross margin as a percentage of sales, 2022 (benchmarked to the 2022 Economic Census, released 31 Aug 2026; earlier years 2021/2020/2019 in brackets): Electronic shopping and mail-order houses (NAICS 4541) 39.6% (40.8 / 39.8 / 39.9). Nonstore retailers (454) 40.0% (41.3 / 40.4 / 40.5). Clothing and clothing accessories stores (448) 49.6% (50.7 / 42.4 / 46.9); clothing stores (4481) 50.6%. Electronics and appliance stores (443) 29.4% (33.4 / 28.8 / 30.7). Sporting goods, hobby, musical instrument and book stores (451) 45.2% (45.3 / 39.5 / 42.9); 4511 subgroup 44.6%. Miscellaneous store retailers (453, includes gift shops) 53.6%. All retail 31.1%. Hobby, toy and game stores are not published separately. The methodology page calls this the final ARTS release, employer firms only.
- 来源：US Census Bureau, Annual Retail Trade Survey 2022 (benchmarked), gross margin percentage table — https://www2.census.gov/programs-surveys/arts/tables/2022benchmarked/gmper.xlsx
- 许可：No licence statement in the table or on the pages opened; Census asks to be cited as source. Publishing fitted parameters: no restriction stated. Redistribution and commercial use: not stated.
- 在模拟器里的用法：Sets the cost-to-price ratio: cost of goods is about 60% of price for online retail, 50% for apparel, 70% for electronics and 55% for toys/hobby, i.e. price about 1.66x, 1.98x, 1.42x and 1.82x cost of goods.
- 局限：Latest year is 2022 and no later release exists. Aggregates dominated by large chains and by Amazon within 4541. Electronics stores sell mostly devices, not high-margin accessories. Gross margin is before shipping, marketing and platform costs.

### cost-C11 · Wholesale gross margins (AWTS)

- 核验：已更正（下面是更正后的说法）
- 结论：The cited file does contain the claimed figures, but it has been superseded. Census re-released AWTS 2022 on 31 Aug 2026 in a separate '2022revised' folder, adjusted to the 2022 Economic Census on a 2017 NAICS basis. Revised gross margin as a percent of sales, 2022 (2021 / 2020): Apparel, piece goods and notions (4243) 43.7% (40.5 / 31.4); Household appliances and electrical and electronic goods (4236) 27.5% (27.7 / 25.8); Miscellaneous durable goods (4239) 26.1% (27.5 / 27.1); all merchant wholesalers except manufacturers' sales branches and offices 20.3% (20.9 / 19.8).
- 核验者备注：Parsed both spreadsheets. The original table at the researcher's URL (2017 Economic Census basis) reads 43.6 / 40.4 / 31.1, 27.6 / 27.8 / 25.8, 26.2 / 27.5 / 27.2 and 20.1, exactly as claimed. Differences from the revised table are at most 0.3 points, so the example arithmetic barely moves (about $5.61 either way). The 'limits' line calling this the initial release with 2022 as the last year should be updated: a benchmarked revision exists. Toy and hobby wholesalers are still not shown separately. Licence as for C10.
- 来源：US Census Bureau, Annual Wholesale Trade Survey 2022, Table 4 — https://www2.census.gov/programs-surveys/awts/tables/2022/2022_awts_purchmarg_nomsbo_table4.xlsx
- 许可：Same as C10.
- 在模拟器里的用法：If a rival buys from a US importer-wholesaler rather than importing, stack wholesale then retail margin. Example arithmetic (mine): toy landed at $2.27, 26.2% wholesale and 45.2% retail margin gives about $5.60 retail, about 2.5x landed cost.
- 局限：Initial 2022 release, adjusted to the 2017 Economic Census. 4-digit groups are broad; toy wholesalers are not shown separately. 2022 is the last year.

### cost-C12 · Amazon seller profit margins (vendor survey)

- 核验：已确认
- 结论：Jungle Scout survey run 1 Dec 2023 to 3 Jan 2024 (nearly 2,000 respondents; 1,064 sellers with a live listing). Self-reported profit margin: 1-5% for 12% of sellers; 6-10% for 16%; 11-15% for 13%; 16-20% for 15%; 21-25% for 15%; 26-50% for 13%; 51-100% for 1%; not currently profitable 13%. So 57% report margins above 10%. Monthly sales: under $500 for 31%; $501-1,000 for 17%; $1,001-5,000 for 22%; $5,001-10,000 for 11%; $10,001-25,000 for 7%; above $25,000 for about 11%. Start-up spend: 64% under $5,000. The 2025 report page (survey 10-27 Jan 2025, nearly 1,500 respondents) gives only challenges: 38% cite higher shipping costs, 34% rising cost of goods, 32% advertising costs.
- 来源：Jungle Scout, 'How Much Money Do Amazon Sellers Make? (2024 Update)', published 22 Jul 2024; State of the Amazon Seller 2025 landing page. VENDOR SURVEY. — https://www.junglescout.com/resources/articles/how-much-do-amazon-sellers-make/
- 许可：2025 report page allows sharing and publishing findings with attribution and a link to Jungle Scout. Underlying data not available. Commercial use: not stated.
- 在模拟器里的用法：Calibrates the spread of net margins across small rival sellers (a wide distribution with a loss-making tail of about 13%) and the firm-size distribution.
- 局限：Vendor survey of its own audience, self-reported, self-selected, English only, Amazon marketplace not own-store. 'Profit margin' is undefined (probably net). The full reports are gated or too large to read here; the 2025 margin distribution was not seen.

### cost-C13 · Marketplace fee burden on third-party sellers

- 核验：已确认
- 结论：Marketplace Pulse (13 Feb 2023) estimates Amazon takes more than 50% of a typical seller's revenue, up from about 40% five years earlier: referral fee 15% (as low as 8% in some categories), Fulfillment by Amazon 20-35% including storage, advertising up to 15%. It is based on profit-and-loss statements from an unspecified sample of sellers. The FTC's press release of 26 Sep 2023 says the combined fees "force many sellers to pay close to 50% of their total revenues to Amazon."
- 来源：Marketplace Pulse article (industry analyst); FTC press release 'FTC Sues Amazon for Illegally Maintaining Monopoly Power' — https://www.marketplacepulse.com/articles/amazon-takes-a-50-cut-of-sellers-revenue
- 许可：Marketplace Pulse: not stated. FTC: US government publication, no licence statement on the page.
- 在模拟器里的用法：Cost floor for rival marketplace sellers: with fees near 50% of price and cost of goods 20-30%, their minimum viable price is about 3-4x landed cost. An own-store firm swaps these fees for its own shipping and marketing costs.
- 局限：Sample size and years not disclosed; the FTC figure is a litigation allegation. Amazon only. The simulated firm sells on its own store, so this applies to rivals.

### cost-C14 · Amazon independent seller size (company report)

- 核验：已确认
- 结论：Amazon states that US independent sellers averaged more than $290,000 in annual sales in 2024, that over 55,000 exceeded $1 million, and that more than 60% of sales in its store come from independent sellers.
- 来源：Amazon, 2024 Small Business Empowerment Report news post, 20 May 2025. COMPANY-PUBLISHED. — https://www.aboutamazon.com/news/small-business/amazon-2024-small-business-empowerment-report
- 许可：Not stated.
- 在模拟器里的用法：Scale check for the simulated firm's revenue (mean about $290k per year, heavily right-skewed).
- 局限：Company PR; a mean, not a median, and it conflicts with the Jungle Scout median (most sellers under $5,000 per month). No cost or price data.

### cost-C15 · Public-company gross margins by industry

- 核验：已确认
- 结论：Damodaran's US industry margins (updated January 2026). Gross margin: Apparel 56.88% (35 firms; SG&A 47.62% of sales; net margin 3.85%). Electronics (Consumer & Office) 38.77% (8 firms). Recreation 39.79% (49 firms). Retail (Special Lines) 35.30% (94 firms). Retail (General) 33.18% (23 firms). Total market 37.76% (5,994 firms). No 'Retail (Online)' row appeared in the page as read.
- 来源：Aswath Damodaran, NYU Stern, 'Margins by Sector (US)' — https://pages.stern.nyu.edu/~adamodar/New_Home_Page/datafile/margin.html
- 许可：Not stated on the page; source given as 'multiple data services'.
- 在模拟器里的用法：Cross-check for brand-owner margins: apparel brands that design and import earn about 57% gross margin, above the 50% of clothing retailers; nearly all of it is consumed by SG&A.
- 局限：Listed companies only, mixing manufacturers, brands and retailers. Small firm counts for electronics. Not import-specific.

### cost-C16 · UN Comtrade as HS6 fallback

- 核验：已确认
- 结论：The Comtrade public preview endpoint returned annual US import records (reporter 842, partner China and World, 2023-2025) at HS 6-digit without any key, including customs (FOB) value, CIF value and quantity in number of items for 950300, 610910, 610990, 420232, 420292, 854442, 850440 and 851830. Net-weight fields were flagged as estimated and were inconsistent between 2023 and 2024.
- 来源：UN Comtrade public preview API; UN Publications page on Comtrade subscriptions — https://comtradeapi.un.org/public/v1/preview/C/A/HS?reporterCode=842&period=2024&partnerCode=156&cmdCode=950300&flowCode=M
- 许可：UN Publications page: subscriptions are for internal use; re-dissemination requires an active Premium Pro subscription, with fee exceptions for up to 100,000 records or free public visualisation/analytics. The official licence page returned 404. Publishing fitted parameters looks permitted as transformed data; redistribution of raw data restricted; commercial use not clearly stated.
- 在模拟器里的用法：Keyless cross-check of DataWeb numbers and a way to compare China with all origins at HS6.
- 局限：HS6 only, annual in what I pulled, 500-record preview limit. Use item counts, not weights. I parsed 2023 and 2024 only.

### cost-C17 · BLS import price index series (cost drift)

- 核验：已确认
- 结论：Verified series, not seasonally adjusted, value for Oct 2026 (Jan 2024 in brackets where pulled): EIUCOCHNTOT, imports from China, all industries, Dec 2003=100: 101.5 (100.6), +0.9%. EIUIR41120, end use 41120 toys, games and sporting goods, 2000=100: 114.2 (112.0), +2.0%. EIUIR400, end use 400 apparel, footwear and household goods: 120.0 (118.3), +1.4%. EIUIR40000, apparel and household goods, cotton: 117.7. EIUIR41, durables manufactured: 97.0. EIUIR412, home entertainment equipment: 47.5. EIUIZ315, NAICS 315 apparel manufacturing, Dec 2005=100: 120.9. EIUIZ33993, NAICS 33993 doll, toy and game manufacturing: 104.9. EIUIZ335, NAICS 335 electrical equipment, appliances and components: 127.9. EIUIZ334, NAICS 334 computer and electronic products: 82.5. The China index is published for all industries only.
- 来源：BLS Import/Export Price Indexes: data.bls.gov series pages, public API v1, and release tables for October 2026 — https://data.bls.gov/timeseries/EIUCOCHNTOT
- 许可：BLS: "everything that we publish, both in hard copy and electronically, is in the public domain"; BLS asks to be cited. Parameters, redistribution and commercial use all permitted.
- 在模拟器里的用法：Monthly drift of pre-duty unit cost by category. Because these indexes barely moved while calculated duties rose 20-45 points (C9), model tariffs as a separate step process on top.
- 局限：No China x product index. End-use and NAICS groups are broader than our products. I did not verify in this session whether the indexes exclude duties. October 2026 12-month changes are blank in the release because of the 2025 appropriations lapse.

### cost-C18 · BLS CPI item series (retail price-level drift)

- 核验：已确认
- 结论：CPI-U, US city average, not seasonally adjusted, Oct 2026 (Jan 2024 in brackets): CUUR0000SERE01 Toys, 1982-84=100: 30.374 (28.393), +7.0%. CUUR0000SAA Apparel, 1982-84=100: 138.437 (127.946), +8.2%. CUUR0000SEAA03 Men's shirts and sweaters, Dec 1997=100: 86.140. CUUR0000SEEE04 Telephone hardware, calculators and other consumer information items: 84.148 (110.669), -24.0%; the series page showed base Dec 2024=100. Sub-indexes CUUR0000SAA1 (men's and boys' apparel) and CUUR0000SAA2 (women's and girls' apparel) also exist.
- 来源：BLS Consumer Price Index: data.bls.gov series pages and public API v1 — https://data.bls.gov/timeseries/CUUR0000SERE01
- 许可：Same as C17 (public domain).
- 在模拟器里的用法：Drift of the market price level by category: toys and apparel rising 2-3% a year over 2024-2026, phone hardware falling about 9% a year. Compare with cost drift to get margin squeeze.
- 局限：No CPI item for cases, cables or chargers; SEEE04 is dominated by quality-adjusted phones and overstates deflation for accessories. Apparel is strongly seasonal in NSA form. Titles for SAA1 and SAA2 were not checked on series pages.

### cost-C19 · Pass-through of import cost to retail price (academic)

- 核验：已确认
- 结论：Cavallo, Gopinath, Neiman and Tang (NBER WP 26396, Oct 2019): a 20% tariff on Chinese goods was associated with an 18.5% rise in the total price paid by US importers, but only a 0.9% rise in retail prices of affected household goods and 1.4% for electronics after one year at two top-10 US retailers (regression coefficient 0.044: a 10-point tariff gives +0.44% retail). Data: over 90,000 products, about 43,000 from China, Jan 2017 to Jul 2019. Median price spell 9.7 and 8.5 months; 49% and 37% of products never changed price in the sample. The authors conclude retailers absorbed much of the cost through lower margins.
- 来源：Cavallo, Gopinath, Neiman, Tang, 'Tariff Passthrough at the Border and at the Store', NBER Working Paper 26396 (later AER: Insights 2021) — https://www.nber.org/system/files/working_papers/w26396/w26396.pdf
- 许可：NBER working paper, authors' copyright; citing its estimates is fine, underlying retailer data are proprietary.
- 在模拟器里的用法：Rival and market prices should respond weakly and slowly to cost shocks (short-run pass-through of landed cost to retail well under 10%), and list prices should be sticky with spells of 8-10 months.
- 局限：Two very large multi-channel retailers in 2018-19, not small online sellers. Retailers front-loaded inventory, so longer-run pass-through may be higher. Does not give margin levels.

### cost-C20 · Markup levels for consumer products (academic cross-check)

- 核验：已确认
- 结论：Döpper, MacKay, Miller and Stiebale (2 Mar 2022 draft) estimate demand for 133 US consumer product categories in NielsenIQ scanner data, 2006-2019. The mean of within-category median Lerner indexes, (price minus marginal cost) over price, rises from about 0.45 in 2006 to over 0.60 in 2019. Anderson, Rebelo and Wong (NBER WP 24434) measure retail gross margins from replacement cost at two retailers but withhold the level for confidentiality; they find margins stable over the cycle and higher in richer regions.
- 来源：Döpper, MacKay, Miller, Stiebale, 'Rising Markups and the Role of Consumer Preferences' (SSRN 3939126, NBER conference version); Anderson, Rebelo, Wong, 'Markups Across Space and Time' — https://conference.nber.org/conf_papers/f163346/f163346.pdf
- 许可：Papers are authors' copyright; NielsenIQ data are licensed and not redistributable. Citing published estimates is fine.
- 在模拟器里的用法：Upper cross-check: marginal cost is 40-55% of shelf price for packaged consumer goods, consistent with the 50-60% cost share from ARTS. Supports keeping margins roughly constant over the business cycle.
- 局限：Grocery, drug and mass-merchandise packaged goods, not toys, apparel or electronics accessories. Model-based markups over marginal cost across the whole chain, not retailer over import cost. Draft version, not the published one.

### 这个方向没找到可靠来源的

- Purchase prices a small seller actually pays for small lots (Alibaba/1688-type quotes, minimum-order pricing): no open dataset with usable terms found. Customs unit values are averages over all importers, including very large buyers, so they likely understate a small firm's unit cost.
- Dispersion of unit cost within an HTS10 line: I computed means only. Official statistics have no shipment-level records; dispersion would have to be approximated from variation across countries, districts and months in the Census bulk file, which I did not download (292 MB, needs user approval).
- HTS10 coverage is one DataWeb query: 22 codes, China only, annual 2024 and 2025. Monthly series, other Asian origins, 2026 year-to-date, and extra lines (4202.92.xx and 4202.99.90 cases, 9504/9505 games and festive goods, 8507.60 power banks, 6110 sweatshirts) were not pulled because the shared browser tab was taken over by another agent.
- Phone cases have no dedicated HTS10 line. CBP's rulings site is script-rendered and could not be read; only search snippets of an aggregator suggested hard plastic cases go to 3926.90.99 and textile or other cases to 4202.92 / 4202.99. Treat the classification as unverified.
- Census trade API needs a key (not requested). Whether USA Trade Online requires a free account was seen only in secondary library pages.
- No explicit public-domain or licence statement was found on the Census or USITC pages opened; only citation requests and the API terms.
- ARTS has no separate line for hobby, toy and game stores or for electronics-accessory sellers, ends in 2022, and is described as the final release. I found no equivalent gross-margin table from the Annual Integrated Economic Survey. The ARTS methodology page did not define which costs enter gross margin.
- Cost structure of small own-store (direct-to-consumer) importers: no credible open source for cost of goods, outbound shipping, payment fees and advertising as shares of revenue. Seller-level evidence found is Amazon-marketplace only and from vendor or company sources.
- Jungle Scout full reports: the 2024 PDF exceeded the fetch size limit and the 2025 report is behind a form asking for personal details; the 2025 margin distribution (57% above 10%, 28% above 20% per secondary sites) was not seen in primary. SmartScout's 2025 seller survey returned HTTP 403.
- BEA PCE bridge and margin-detail tables (producer value versus transport, wholesale and retail margins by consumption category) now sit in an interactive application I could not read; would be the best official decomposition of price into cost and margins by category.
- Economic Census 2022 wholesale margins at 5-6 digit NAICS (e.g. toy and hobby goods wholesalers) exist but the table is served through the keyed Census API.
- Retail pass-through of the 2025-26 tariffs: the HBS Pricing Lab tariff tracker (Cavallo, Llamas, Vazquez) page opened but its charts and tables did not load as text, so no numbers were extracted.
- Wholesale-cost-based retail markup levels from Sangani ('Markups Across the Income Distribution') and Gopinath, Gourinchas, Hsieh and Li (2011) were searched but the papers were not opened; no numbers reported.
- BLS publishes no China-specific import price index by product, and no CPI item for phone cases, cables or chargers. Whether BLS import price indexes exclude duties was not verified in this session.
- Low-value direct-to-consumer parcels are outside HTS10 statistics, so the cost basis of cross-border rivals shipping from Asia is not observable in these sources.

---

## 三、同一商品在不同卖家之间的价差，以及价格变动

### dispersion-C01 · Cross-seller price dispersion, identical good, online (all categories)

- 核验：已确认
- 结论：US, May 2010-Feb 2012, 29,753 goods with multiple sellers on a major shopping/price-comparison platform. Weekly cross-seller dispersion of posted prices averaged over goods: CV 21.5% unweighted, 19.9% click-weighted; SD of log price 23.6 log points unweighted, 20.3 click-weighted; SD after removing good and seller fixed effects 21.2 unweighted, 17.5 click-weighted (Table 8). Alternative measures (Table G14, unweighted / between-good click weights): gap between two lowest prices 27.6 / 21.1 log points; range 40.7 / 50.1; interquartile range 34.6 / 26.1; mean-minus-min 24.4 / 24.8. UK (17,715 goods): CV 19.4% / 18.6%, SD log price 21.3 / 18.6, net of seller effects 16.5 / 14.9. Seller fixed effects account for about 25-30% of dispersion in the US. Click-weighted CV rises from about 15% to 20% over the first 70 weeks of product life (Figure 3).
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Price Setting in Online Markets: Does IT Click?, JEEA 16(6):1764-1811; author accepted manuscript May 2017, Table 8, Table G14, Figure 3 — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Microdata: the Table 1 source note says they are proprietary and were provided under a non-disclosure condition, so they are not public and cannot be redistributed. Manuscript copy: the Swansea repository cover page allows reproduction for personal research, study, educational or non-commercial purposes only. Reuse of the published summary statistics as fitted parameters: not stated (citing published numbers). Commercial use of microdata: not available at all.
- 在模拟器里的用法：Parameter (a): draw each rival's log price offset around the product reference price with total SD about 0.20 (0.24 upper, 0.175 if a seller-level premium is modelled separately). Split it into a seller-level component (about a quarter to a third of the variance) plus a seller-by-product component. Use gap of 21-28 log points and range of 41-50 as validation targets for the simulated rival set, and let dispersion widen by about a third over a product's first 70 weeks.
- 局限：2010-2012 data, before repricing software became widespread. Prices exclude tax and shipping, so some of the spread is shipping-fee shifting. Platform is a price-comparison site, not a marketplace with a Buy Box. Sample is goods with at least one click per day. Product identifiers are masked.

### dispersion-C02 · Frequency and size of online price changes (all categories)

- 核验：已确认
- 结论：US, May 2010-Feb 2012, weekly data. Posted prices: median weekly frequency of price change 14.0% unweighted and 19.3% click-weighted (no imputation); 8.2% and 15.7% with imputation of missing weeks; implied spell duration 6.6 / 4.7 / 11.6 / 5.8 weeks. Regular prices (one-week sale filter): 8.8% / 14.5% (no imputation), 7.0% / 12.9% (imputation); duration 10.9 / 6.4 / 13.9 / 7.3 weeks. Median absolute size of a price change: 11.0 log points unweighted, 11.2 click-weighted (regular prices 10.9 / 10.9). Offline comparison quoted from Nakamura-Steinsson: 4.7% weekly posted, 2.1% regular, size 10.7 and 8.5 log points. UK: posted 12.8% / 20.0%, size 5.1 / 8.5 log points. Text states increases and decreases are about equally frequent. 11.9% of US goods never change price over their observed life, accounting for 1.3% of clicks (Table 5). Cross-seller synchronisation of price changes: mean 10.2% unweighted, 15.7% click-weighted; 41.3% at a three-month horizon (Table 6).
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Tables 4, 5, 6 — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Same as C01: proprietary microdata under non-disclosure, not redistributable; reuse of published statistics not stated.
- 在模拟器里的用法：Parameter (b): per-rival weekly probability of a price change 0.14 baseline (0.19 for high-traffic products, 0.09 if temporary sales are generated by a separate process). Size of change: absolute log change with median 0.11, sign roughly 50/50. Give about 12% of low-traffic rival listings a price that never moves. Rivals' changes should be nearly independent within a week (synchronisation 10-16%), not a common shock.
- 局限：2010-2012. Price-comparison-site sellers, many small. Imputation choice moves the unweighted frequency from 14% to 8%. A change is counted if above 0.1% in absolute log terms.

### dispersion-C03 · Frequency and depth of temporary sales online (all categories)

- 核验：已确认
- 结论：US, May 2010-Feb 2012. Sales identified by a V-shaped filter (price returns to its prior level within one or two weeks). Mean weekly frequency of sales: 1.3% unweighted and 1.7% click-weighted (one-week filter, no imputation); 1.9% and 2.6% (two-week filter); up to 2.2% / 2.7% with imputation. The median good has zero sales (unweighted). Median absolute sale size: 10.5-11.9 log points unweighted, 4.4-5.3 click-weighted. Offline comparison quoted in the same table: 1.9% weekly frequency, 29.5 log points size (US). UK online: 0.9-1.6% frequency, size 5.7-6.2 log points unweighted. Synchronisation of sales across sellers of the same good is below 2%.
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Table 3 and Appendix Table G3 text — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Same as C01.
- 在模拟器里的用法：Parameter (c), lower bound: a rival is in a short temporary markdown in about 1.5-2.5% of weeks, with depth around 5-12%, and more than half of products never have one. Rival sales are not coordinated with each other.
- 局限：The filter only catches short V-shaped cuts on a price-comparison feed. It misses long clearance markdowns, coupon codes, strikethrough list-price discounts and event sales, so it understates the share of time on discount as shoppers see it. No sale flags in the data. 2010-2012.

### dispersion-C04 · Category values: apparel, electronics, toys (frequency, size, dispersion)

- 核验：已确认
- 结论：US, May 2010-Feb 2012, by broad category (unweighted / between-good click-weighted). Median weekly frequency of posted price change (Table E1): Apparel and Accessories 10.3% / 10.8%; Electronics 14.6% / 21.6%; Toys and Games 17.0% / 19.9%. Regular prices: apparel 6.6% / 8.3%; electronics 9.7% / 16.8%; toys 10.9% / 15.4%. Median absolute size of price change in log points (Table E2): apparel 14.0 / 13.3; electronics 14.7 / 13.2; toys 19.9 / 18.3. Cross-seller dispersion (Table E5): CV apparel 15.6% / 16.2%, electronics 20.6% / 18.6%, toys 20.7% / 22.3%; gap between two lowest prices apparel 17.8 / 15.3 log points, electronics 26.0 / 18.8, toys 27.6 / 28.8; range apparel 27.9 / 34.8, electronics 40.9 / 54.1, toys 39.1 / 51.8; interquartile range apparel 23.4 / 20.4, electronics 32.8 / 22.3, toys 33.5 / 33.0. Cross-seller synchronisation mean (Table E3): apparel 10.1% / 10.3%, electronics 12.7% / 18.0%, toys 8.5% / 13.4%. Category sample sizes in Table 1: electronics 7,606 goods and 8,888 sellers; toys and games 2,777 and 3,350; apparel and accessories 2,645 and 2,061.
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Table 1 and Appendix Tables E1, E2, E3, E5 — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Same as C01.
- 在模拟器里的用法：Category-specific versions of (a) and (b). Apparel: SD of log rival price about 0.16, weekly change probability about 0.10. Electronics accessories: SD about 0.19-0.21, weekly probability 0.15-0.22. Toys/gifts: SD about 0.21-0.22, weekly probability 0.17-0.20. Use the category ordering of change size (toys largest) rather than the absolute levels.
- 局限：Table inconsistency I could not resolve: the all-goods median size in Table E2 (11.0 log points) is below every category median except two tiny categories, although category counts sum to the all-goods count; treat category size levels with caution. Apparel category includes jewellery and watches. Electronics is dominated by computers and components, not phone cases, cables or chargers. 2010-2012.

### dispersion-C05 · Cross-product distribution of price levels online

- 核验：已确认
- 结论：US, May 2010-Feb 2012, 52,776 goods across 22 broad categories. Distribution over goods of the average price: 5th percentile $4, 25th $11, median $25, 75th $71, 95th $474; mean of log price 3.37, SD of log price 1.53 (unweighted). Click-weighted: 5th $7, 25th $22, median $61, 75th $192, 95th $852; mean log 4.15, SD 1.51. Text: about a quarter of goods cost $11 or less and about 20% cost $100 or more. UK: median 19 pounds, mean log 3.13, SD 1.56. My own check, not in the paper: a log-normal with mean 3.37 and SD 1.53 implies percentiles of about $2.4, $10.4, $29, $82, $360, so the data are close to log-normal with a thinner left tail and heavier right tail.
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Table 2 — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Same as C01.
- 在模拟器里的用法：Shape evidence for price tiers: draw synthetic product reference prices from a log-normal (or log-normal with a slightly heavier right tail). The pooled SD of 1.53 is an upper bound for any single category, since it mixes all 22 categories; within-category SD must come from another source. Shows that clicked (sold) products are about 2.4 times pricier at the median than listed products.
- 局限：Pooled over all categories; no per-category percentiles are reported. 2010-2012 dollars. Prices exclude tax and shipping. The log-normal comparison is my calculation from the published moments, not a fitted test.

### dispersion-C06 · Do low-price sellers get more clicks; is a seller's price rank persistent

- 核验：已确认
- 结论：US and UK, 2010-2012. Weighting by clicks shifts the distribution of a seller's log deviation from the median seller price left by approximately 10 percent; the clicks-versus-relative-price curve is steep below the median price and flatter above it (Figure 1). Price rank is persistent: 16.3% of US price lines are almost always (over 95% of the time) in the cheapest quartile (10.4% click-weighted); 43% almost never appear in the cheapest quartile and 60% almost never in the most expensive. The average SD of time shares across quartiles is 0.31 unweighted and 0.33 click-weighted in the US, on a scale where 0 is purely rotating dispersion and 0.43 is purely fixed positions (Table 9). Conversion from clicks to purchases is cited as about 2-3% from an industry source.
- 来源：Gorodnichenko, Sheremirov & Talavera (2018), Figure 1 and Table 9 — https://cronfa.swansea.ac.uk/Record/cronfa35956/Download/0035956-07102017171421.pdf
- 许可：Same as C01.
- 在模拟器里的用法：Parameter (d) and structure of (a): demand share should be convex in price rank at the low end, with the average clicked price about 10% below the average listed price. Rival price positions should be mostly persistent (a fixed seller-by-product offset), with only a minority of the variance re-drawn over time.
- 局限：Clicks, not sales. Figure 1 is read from the text description; no table of click share by price rank is given. Price-comparison platform where on-screen order also depends on advertising bids and quality rank.

### dispersion-C07 · Online price setting for consumer electronics on a price-comparison site (US and Canada)

- 核验：已确认
- 结论：More than 115,000 goods and nearly 20 million price quotes scraped from a price-comparison website, 16 Nov 2008 to Sept 2013; 55 narrow categories in cameras, computers, electronics (including audio and video cables, portable device accessories, headphones) and software. US means across goods (Table 3): SD of log price across sellers 0.159 (median 0.140, quartiles 0.077 and 0.220); interquartile range of log price 0.173; weekly frequency of price change 0.197 (median 0.191); median absolute log price change 0.042 (median good 0.030); weekly frequency of sales 0.022; mean sale size 0.071; synchronisation of price changes 0.187; number of sellers per good 3.37 (median 2.87); share of prices at round 9-ending dollar amounts 0.194; median log price 5.33 (SD 1.42), i.e. about $200. Canada: SD of log price 0.128, weekly frequency 0.367, sellers 2.43. Text: serial correlation of a good's dispersion is above 0.85, and more expensive goods have smaller log dispersion. Table 4 for six narrow US categories gives weekly posted frequency 10-29% and mean absolute change 4.8-11.1% on this site. A price change is counted only if above 1% in absolute value.
- 来源：Gorodnichenko & Talavera (2017), Price Setting in Online Markets: Basic Facts, International Comparisons, and Cross-Border Integration, AER 107(1):249-282; author manuscript, Tables 1, 3, 4 — https://cronfa.swansea.ac.uk/Record/cronfa31861/Download/0031861-02032017101937.pdf
- 许可：Paper copy: Swansea repository terms (personal research, educational or non-commercial reuse). Data: scraped by the authors; a replication package is listed on openICPSR (project 113002, DOI 10.3886/E113002V1) but I could not open that page (HTTP 403), so its licence, redistribution and commercial-use terms are not verified.
- 在模拟器里的用法：Electronics-specific check on (a), (b), (c): SD of log rival price 0.14-0.16, weekly change probability about 0.20, about 3 rivals per SKU, weekly temporary-sale probability about 2% with depth about 7%. Supports making log dispersion decline with price level and making each product's dispersion highly persistent. About 19% of prices sit at 9-ending dollar points.
- 局限：Higher-ticket electronics (typical price about $150-200), not low-priced accessories specifically; category-level moments for cables and accessories are in an appendix I did not see. The absolute-change statistic (3-4%) is much smaller than in C02 (11 log points) because of a different site, sample and aggregation. 2008-2013.

### dispersion-C08 · Gap between two lowest prices versus number of sellers

- 核验：已更正（下面是更正后的说法）
- 结论：Published article (J. Industrial Economics 52(4):463-496, abstract as indexed on EconPapers): four million daily price observations for more than 1,000 consumer electronics products on Shopper.com; the gap between the two lowest prices averages 23 percent when two firms list prices and falls to 3.5 percent where 17 firms list prices. The Kelley working-paper abstract (2004-03) says 22 percent. Working paper dated July 2001, which I opened in full: 4 million prices for the top 1,000 products, 2 Aug 2000 to 31 Mar 2001; average price $513; 17.27 firms per product on average; raw average percentage gap about 23% with two firms, about 4% with ten firms, under 3% with fifteen or more, 3.5% at 17 firms; overall average gap 4.39% (all listings) to 4.67% (multi-price listings), by popularity quartile 3.79%-5.38%; CV 9.10%-9.69%; range about 23% with two firms rising to about 40% with five or more. Regression with rank and time fixed effects: relative to products with more than 20 firms, the gap is about 13.5 percentage points higher with fewer than five firms and about 3.2 points higher with 5 to 10 firms, with little difference beyond 10 firms.
- 核验者备注：The researcher's descriptions of the EconPapers working-paper abstract and of the handbook chapter (section 3.2.3 text and Table 1b: CV 9.1%-9.7%, gap 3.79%-5.38%, 2000-2001) are accurate; I read both. Two fixes matter for simulator use. First, the published abstract says 23%, not 22%. Second, the handbook's '14% / 3% / under 1%' figures line up with the working paper's regression differentials relative to the more-than-20-firms group (13.5, 3.2, about 0), not with raw gap levels. The raw gap with more than 10 sellers is about 3-4%, not under 1%, so 'under 1% beyond that' should not be used as a validation target for order statistics. The journal full text itself is paywalled and I did not open it; the July 2001 draft is an earlier version and its tables may differ from the published ones.
- 来源：Baye, Morgan & Scholten (2004), Price Dispersion in the Small and in the Large, J. Industrial Economics 52(4):463-496 (not opened); seen via EconPapers abstract of Kelley WP 2004-03 and Baye, Morgan & Scholten, Information, Search, and Price Dispersion (handbook chapter draft), section 3.2.3 and Table 1b — https://faculty.haas.berkeley.edu/rjmorgan/Information%20Search%20and%20Price%20Dispersion.pdf
- 许可：Not stated on the pages opened. Underlying data were collected by the authors from a public comparison site; no public data release found.
- 在模拟器里的用法：Makes the low end of the rival price distribution depend on the number of rivals: expected gap between cheapest and second-cheapest rival about 14-22% with 2-4 rivals, about 3-4% with 5-17 rivals, under 1% beyond that. Use as a validation target for the order statistics of simulated rival prices.
- 局限：Journal text and tables not opened (working-paper link dead, publisher paywalled). The two summaries give different bins and are not directly comparable. Consumer electronics on one US comparison site, 2000-2001.

### dispersion-C09 · Persistent dispersion on a US price-comparison site, consumer electronics

- 核验：已确认
- 结论：36 best-selling consumer electronics products on Shopper.com, Nov 1999 to May 2001 (18 months), on average over 20 firms listing each product. Pooled over product-dates (Table 2): range of prices averages 57.1% of the lowest price (median 42.7%, 5th-95th percentile 7.6%-176.4%); coefficient of variation averages 12.6% (median 9.7%, 5th-95th 3.6%-32.5%); gap between the two lowest prices averages 6.2% of the lowest price (median 2.0%, 75th percentile 6.3%, 95th 28.6%); average price exceeds the lowest price by 21.8% on average (median 17.4%). In dollars: mean range $75.99, mean gap $8.52. Over time the percentage range fell from 70-80% to under 30% and the CV from about 13% to about 9% as the number of listing firms fell from about 28 to 10; the percentage gap stayed around 5%. After controlling for firm characteristics, 28% of price variation remained unexplained (abstract).
- 来源：Baye, Morgan & Scholten, Persistent Price Dispersion in Online Markets, draft 4 April 2002, Table 2 and Figure 2 text — https://faculty.haas.berkeley.edu/rjmorgan/ppd.pdf
- 许可：Not stated in the document. Data not publicly released as far as the document says.
- 在模拟器里的用法：Second anchor for (a) in thick markets with 10-28 rivals: CV 9-13%, range 30-80% of the lowest price, gap about 2-6%. Shows the range is driven by a few high-priced outliers while the bottom of the distribution is tight, so the rival price distribution should be right-skewed in levels.
- 局限：1999-2001, 36 products only, higher-priced electronics and software, list prices mostly excluding shipping. Related working paper, not the 2004 journal article named in the task.

### dispersion-C10 · Dispersion of prices for identical and near-identical goods (offline groceries)

- 核验：已确认
- 结论：Kilts-Nielsen Consumer Panel, US, 2004-2009: over 300 million transactions by 50,000 households for over 1.4 million goods in 54 geographic markets. Expenditure-weighted average SD of normalised prices within a market and quarter (Table 2): 0.19 for an identical barcode; 0.21 when generic brands are pooled; 0.25 when brands are pooled (same features and size); 0.36 when brands and sizes are pooled. 90-10 price ratio 1.72 / 1.79 / 2.04 / 2.61; 90-50 ratio 1.26 at barcode level; 50-10 ratio 1.35. The SD exceeds 10% for more than 90% of good-market-quarters. The typical distribution is symmetric, unimodal and leptokurtic (more mass at the centre and thicker tails than a Normal). Variance decomposition (Table 3): store-level expensiveness 6-15%, store-by-good component 24-43%, transaction (over-time) component 46-70%.
- 来源：Kaplan & Menzio (2015), The Morphology of Price Dispersion, International Economic Review 56(4):1165-1206, Tables 2 and 3 — https://gregkaplan.uchicago.edu/s/kaplan_menzio_ier_2015.pdf
- 许可：Paper is journal copyright. Data come from the Kilts-Nielsen data centre under licence (stated in the paper's footnote); redistribution and commercial terms are not stated in the paper and were not checked at the provider.
- 在模拟器里的用法：Parameter (a) when rivals sell comparable rather than identical products: widen the SD of log price from about 0.19-0.20 (same SKU) to about 0.25 (same spec, different brand) and about 0.36 (different brand and size). Shape: use a symmetric fat-tailed distribution for log offsets (Laplace or Student-t) rather than a Normal. Only about 10% of variance should be a pure store-level cheap-or-expensive effect.
- 局限：Offline grocery and drugstore-type goods, transaction prices (include promotions and coupons), within a metro area and quarter. Wrong product type and channel for the simulated firm; use for structure, not level.

### dispersion-C11 · Early online dispersion for books and CDs

- 核验：已确认
- 结论：Not verified in the full article. The abstract in the CMU repository record says: over 8,500 price observations collected over 15 months at 41 internet and conventional retail outlets; internet prices 9-16% lower than conventional outlets depending on treatment of taxes, shipping and shopping costs; internet retailers' price adjustments up to 100 times smaller than conventional retailers'; posted prices across internet retailers differ by an average of 33% for books and 25% for CDs; dispersion is lower online than offline once prices are weighted by proxies for market share. The Baye-Morgan-Scholten handbook table lists the same 33.0% and 25.0% range figures for 1998-1999.
- 来源：Brynjolfsson & Smith (2000), Frictionless Commerce? A Comparison of Internet and Conventional Retailers, Management Science 46(4):563-585; abstract seen in the CMU KiltHub record (figshare API) and cross-checked against the handbook chapter Table 1b — https://api.figshare.com/v2/articles/6471413
- 许可：Repository record is marked In Copyright. Data were hand-collected by the authors; no public data file is attached to the record.
- 在模拟器里的用法：Historical anchor for (a) and (d): the price range across online sellers of an identical item was 25-33% even for commodity media, and share-weighted dispersion is smaller than unweighted because a few branded sellers hold most of the share. Supports giving a dominant branded rival a price premium without losing share.
- 局限：Full text not opened (several mirrors returned 403 or 404). 1998-1999, books and CDs, 8 or so online retailers per title. Range, not SD.

### dispersion-C12 · Duration and size of regular price changes at large US multi-channel retailers

- 核验：已确认
- 结论：Daily web-scraped prices from large US multi-channel retailers (PriceStats data, retailer names confidential), 2008-2017, regular prices excluding one-month V-shaped sales, aggregated with CPI weights. Period averages 2008-2010 / 2011-2013 / 2014-2017 (Table 1): monthly frequency of price change 15.43% / 22.39% / 27.39%; implied duration 6.48 / 4.47 / 3.65 months; frequency of increases 6.89 / 10.27 / 12.49%; decreases 8.94 / 12.12 / 14.96%; absolute size of change 17.45 / 16.24 / 15.02%; share of changes under 1% 6.59 / 5.23 / 8.01%; sales as share of price changes 4.02 / 3.98 / 3.29%. Implied duration by sector in months (Table 2): Clothing and Footwear 6.2 / 5.5 / 5.3; Recreation and Electronics 13.1 / 10.1 / 5.5; Furnishings and Household Goods 14.2 / 12.9 / 5.9; Miscellaneous Goods 13.7 / 10.4 / 7.8; Food 6.4 / 6.6 / 6.4. Posted-price monthly frequency rose from 21% to over 31% (text).
- 来源：Cavallo (2018), More Amazon Effects: Online Competition and Pricing Behaviors, NBER Working Paper 25138 (Jackson Hole paper), Tables 1 and 2 — https://www.nber.org/system/files/working_papers/w25138/w25138.pdf
- 许可：NBER working paper, author copyright, short quotation with credit permitted. Microdata are from a private firm and retailer names are confidential; no public release of this panel is stated.
- 在模拟器里的用法：Parameter (b) for big-box and large-brand rivals as opposed to marketplace sellers: regular price changes about every 5.3 months for clothing and 5.5 months for recreation and electronics, typical absolute size about 15%, decreases slightly more frequent than increases. My conversion (not in the paper): a 27.4% monthly frequency is roughly 7% per week; a 5.3-month duration is roughly 4-5% per week. Also gives a time trend: frequency roughly doubled over 2008-2017.
- 局限：Large multi-channel retailers only, monthly aggregation, sector labels are broad (electronics is merged with recreation). Ends 2017. Weekly figures are my conversions assuming constant hazard.

### dispersion-C13 · Online price changes at multi-channel retailers and price gap to Amazon

- 核验：已确认
- 结论：56 large multi-channel retailers in 10 countries, Dec 2014 to Mar 2016, about 24,000 products and 38,000 observations. US price changes (Table 5, 7,505 observations): mean weekly frequency of price change 5.2% online and 4.6% offline; mean absolute size 23.78% online and 21.31% offline. Online and offline prices identical by retailer type (Table 4): clothing 92% (7 retailers), electronics 83% (5 retailers; online lower 13% of the time; average non-zero difference -9%), household 79%, food 52%, drugstore 38%, office 25%. Amazon versus the same items on eight US multi-channel retailers' websites (Table 8, 342 products, 1,049 observations, items sold by Amazon itself, sales excluded): identical price 38% of the time, Amazon higher 14%, Amazon lower 47%; average difference -5%, and -9% when prices differ.
- 来源：Cavallo (2017), Are Online and Offline Prices Similar? Evidence from Large Multi-Channel Retailers, AER 107(1); NBER Working Paper 22142, Tables 4, 5, 8 — https://www.nber.org/system/files/working_papers/w22142/w22142.pdf
- 许可：NBER working paper, author copyright. The paper says the matched dataset is downloadable from the project website; I did not open that site's terms, so redistribution and commercial-use terms are not verified here.
- 在模拟器里的用法：Cross-rival spread for a dominant marketplace rival versus big-box rivals on the same item: equal price about 38% of the time, otherwise the marketplace is cheaper about three times as often as dearer, by about 9% on average. Weekly change probability for big-box rivals about 5%, with large changes (about 20%).
- 局限：Small price-change sample (563 US changes). Items are those found in physical stores of large retailers. 2014-2016. Table 8 column labels in the working paper are partly mislabelled; I relied on the text for the 38% and -5% figures.

### dispersion-C14 · Sale prevalence and price-change size in scraped US online supermarket data; open data licence

- 核验：已确认
- 结论：One large US supermarket's website, daily, May 2008 to Aug 2010, 30,727 products, 10.2 million observations (Table 2): 19% of observations carry a sale flag and 79% of products have at least one sale; median product life 495 days. Implied duration of posted prices 1.4 months (daily frequency 0.024); mean size of price increases 29% and decreases -22%; 52% of changes are increases (Table 6). Latin American supermarkets in the same paper: 3-8% of observations on sale. Licence facts read from Harvard Dataverse: dataset doi:10.7910/DVN/IAH6Z6 (country microdata files) has custom terms limiting use to academic research and publications; replication package doi:10.7910/DVN/021GV6 is listed under CC0 1.0.
- 来源：Cavallo (2018), Scraped Data and Sticky Prices, Review of Economics and Statistics 100(1); NBER Working Paper 21490, Tables 2, 4, 6; Harvard Dataverse records for both DOIs — https://www.nber.org/system/files/working_papers/w21490/w21490.pdf
- 许可：Dataverse doi:10.7910/DVN/IAH6Z6: custom terms, which state that downloaders "CANNOT USE THE MATERIALS FOR COMMERCIAL PURPOSES OR TO DEVELOP COMMERCIAL PRODUCTS OR SERVICES" (Harvard Dataverse terms of use); use is limited to academic research and publications and identifying retailers is prohibited; redistribution is not granted. Dataverse doi:10.7910/DVN/021GV6: CC0 1.0 per the Dataverse licence field, which would permit publishing fitted parameters, redistribution and commercial use; the two records conflict, so confirm with the author before relying on CC0 for a commercial benchmark.
- 在模拟器里的用法：Parameter (c) upper anchor from data with actual sale flags: a retailer that runs promotions has about one in five product-days on sale and most products are promoted at some point. One of the few openly downloadable daily online price panels, usable to fit a sale on/off process if the licence question is resolved.
- 局限：Groceries from a single supermarket, 2008-2010; wrong product type for all three simulator categories. Sale depth is not reported separately from price-change size.

### dispersion-C15 · Effect of 9-endings on demand

- 核验：无法核实
- 结论：Not verified in the article; effect size could not be confirmed. What I saw: (1) the abstract on the Kellogg faculty page says three field experiments manipulated price endings, a $9 ending increased demand in all three, and the increase was larger for new items than for items sold in previous years. (2) The authors' later chapter on price cues repeats this, adds that $9 endings are less effective when a Sale cue is present, and reports from a separate study that a Sale sign raised demand for a dress by 58%. (3) A Chicago Booth Review article describes a women's clothing catalogue test at $44, $49 and $54 with demand almost identical at $44 and $54 and significantly higher at $49, and says effects in some cases exceeded 50%. A search result attributed to the authors a one-third demand increase when a dress price rose from $34 to $39; I did not see that text myself.
- 核验者备注：Effect size cannot be confirmed from the article: the Springer PDF link returned an access page and the article page redirects to a login; no open author copy was found. What I could confirm: (1) Kellogg research page abstract: three field studies, a $9 ending increased demand in all three, larger increase for new items. (2) Anderson and Simester chapter (Jan 2008 draft), which I opened: same summary, $9 endings less effective with 'Sale' cues, and separately 'demand for a dress increased by 58%' with a Sale sign (citing their 2001 paper). (3) Chicago Booth Review article: $44, $49, $54 test, demand almost identical at $44 and $54 and significantly higher at $49; the 'exceeding 50 percent' phrase there refers to price cues in general, not specifically to $9 endings. The '$34 to $39 raised demand by a third' statement comes from the authors' Harvard Business Review article 'Mind Your Pricing Cues' (Sept 2003), which is paywalled; I saw it only as a quotation on a third-party page. Treat any magnitude as unverified; direction only.
- 来源：Anderson & Simester (2003), Effects of $9 Price Endings on Retail Sales: Evidence from Field Experiments, Quantitative Marketing and Economics 1:93-110 (not opened); Kellogg abstract page; Anderson & Simester, Price Cues and Customer Price Knowledge (chapter draft, Jan 2008); Chicago Booth Review article — https://www.kellogg.northwestern.edu/faculty/anderson_e/htm/personalpage_files/Papers/Price%20Cues%20Book%20Chapter%20Jan%203.pdf
- 许可：Not stated. Experimental data belong to a private catalogue retailer and are not public.
- 在模拟器里的用法：Optional demand feature: a multiplicative demand bonus when a price ends in 9 at the dollar level, larger for newly listed products and switched off when the item is already flagged as on sale. Until the article is read, treat the magnitude as uncertain: direction is confirmed, size plausibly in the tens of percent for mail-order apparel.
- 局限：Article is paywalled and the publisher page blocked automated access. Mail-order women's apparel around 1999-2001, whole-dollar endings ($39 versus $34 or $44), not 99-cent endings online. Effect size unverified.

### dispersion-C16 · Share of time on sale by category, US CPI (mostly offline)

- 核验：已确认
- 结论：BLS CPI Research Database, US, 1998-2005, monthly price quotes, expenditure-weighted (Table II). Fraction of price observations that are sale prices: apparel 34.5%, household furnishings 21.2%, recreation goods 10.9%, other goods 15.3%, processed food 16.6%, all sectors 7.4%. Fraction of price changes due to sales: apparel 87.1%, household furnishings 66.8%, recreation goods 49.1%. Median monthly frequency of regular price change: apparel 3.6% (implied duration 27.3 months), household furnishings 6.0%, recreation goods 6.0% (16.3 months); including sales: apparel 31.0%, furnishings 19.4%, recreation 11.9%. Apparel sales (Table IV): average duration 2.1 months, 35.8% last one month, price returns to the previous regular price after 86.3% of one-month sales. Monthly product substitution rate: apparel 9.9%, recreation goods 6.3% (Table V).
- 来源：Nakamura & Steinsson (2008), Five Facts about Prices: A Reevaluation of Menu Cost Models, QJE 123(4), Tables II, IV, V — https://eml.berkeley.edu/~enakamura/papers/fivefacts.pdf
- 许可：Journal article copyright. The paper describes the CPI Research Database as confidential, so the microdata cannot be obtained or redistributed; reuse of published table values is not addressed (not stated).
- 在模拟器里的用法：Parameter (c) by category for rivals that behave like traditional retailers: apparel on sale about a third of the time, with regular prices almost never changing and nearly all movement coming from sales and seasonal replacement (about 10% of apparel items replaced per month); recreation goods (closest group to toys) about 11% of the time; furnishings and gifts-type goods about 21%.
- 局限：Offline-dominated CPI sample, 1998-2005, monthly sampling (short sales are missed, sale length overstated). Recreation goods is broader than toys. Sale depth by category is in a supplement I did not open.

### dispersion-C17 · Depth of online discounts at holiday peak by category (US)

- 核验：已确认
- 结论：US online retail, 1 Nov to 31 Dec 2025. Peak discount off listed price during the season, with 2024 in brackets: electronics 30.9% (30.1%), toys 29.6% (28%), apparel 25.1% (23.2%), televisions 24.3% (24.2%), computers 23.4% (22.8%), sporting goods 20.3% (19.5%), appliances 20.2% (19.2%), furniture 18.8% (19%). Stated basis: Adobe Analytics transaction data covering over 1 trillion visits to US retail sites, 100 million SKUs and 18 product categories. Season online spend $257.8 billion. Share of units sold for the most expensive goods rose 20% versus the rest of the year (56% in electronics).
- 来源：Adobe newsroom release on the 2025 holiday shopping season, dated 7 Jan 2026 — https://news.adobe.com/news/2026/01/adobe-holiday-shopping-season
- 许可：Corporate press release; reuse terms not stated on the page. Underlying data are proprietary and not released, so nothing to redistribute; citing the published percentages is the only possible use.
- 在模拟器里的用法：Parameter (c) depth for the seasonal event calendar: cap event-week rival markdowns at about 30% for electronics and toys and about 25% for apparel, with year-to-year drift of about 1-2 points. Also supports trading up to pricier items during discount events.
- 局限：These are category-level peak discounts on the best day, measured by one vendor with an undisclosed method (how listed price is defined is not given). Not the average depth, not the share of products discounted, and nothing for the other ten months. Electronics is broad, not accessories.

### dispersion-C18 · Click advantage of the lowest-priced seller

- 核验：已确认
- 结论：Kelkoo UK price-comparison site, 18 popular PDA models sold by 19 retailers, 18 Sept 2003 to 6 Jan 2004: 39,568 clicks and 6,151 product-retailer-day price listings; item prices roughly 130 pounds and up. A firm offering the lowest price gets about 60% more clicks than it would otherwise, a discrete jump on top of a continuous price elasticity of clicks (about -2 in the least competitive markets, more elastic with more sellers). The authors report that ignoring the jump distorts elasticity estimates by 50-100%, and that a 10% price rise that costs a firm the lowest-price position cuts its clicks by about 90% in their example. Conversion from clicks to sales on comparable US sites is cited at about 5% in 2002.
- 来源：Baye, Gatti, Kattuman & Morgan, Clicks, Discontinuities, and Firm Demand Online, working paper November 2006 (published in J. Economics & Management Strategy 18(4), 2009), abstract and sections 1-2 — https://faculty.haas.berkeley.edu/rjmorgan/Shoppers.pdf
- 许可：Not stated. Click logs were provided by the platform with retailer and consumer identities protected; not public.
- 在模拟器里的用法：Parameter (d): add a discrete bonus of about +60% in traffic to whichever seller holds the lowest price for a product, in addition to the smooth elasticity already sourced. Without it the simulator will understate the payoff to undercutting by a cent and overstate the smooth elasticity.
- 局限：One product type (PDAs), UK, 2003-04, a price-comparison site sorted by price; clicks not purchases. On a firm's own web store, where shoppers do not see rivals side by side, the jump should be much weaker.

### dispersion-C19 · Marketplace dynamics: Buy Box and frequency of rival price changes on Amazon

- 核验：已更正（下面是更正后的说法）
- 结论：All numbers in the claim are correct (1,641 products; Crawl1 15 Sept-8 Dec 2014, 837 products; Crawl2 11 Aug-21 Sept 2015, 1,000 products, first two pages of third-party sellers; 196 products in common; 13% static Buy Box price, 50% more than 14 changes, seller constant for 31%; lowest-price baseline 50-60% accuracy; 60% of top-ranked sellers win; 543 algorithmic sellers, 2.4% of all sellers at the threshold of 20 changes; 82% of sales through the Buy Box is a cited outside figure). The licence statement is wrong: the paper states twice that 'we make our code and data available' at http://personalization.ccs.neu.edu, and the project page offers the code and datasets 'to the public' as a downloadable archive (amazon_data.tar.gz, 884 MB compressed) containing the cleaned seller and price lists from both crawls, a README and the list of detected algorithmic sellers. The page asks users to cite the paper and states no licence, so redistribution and commercial-use rights are not granted or addressed. Paper copyright is held by IW3C2.
- 核验者备注：This makes the Chen-Mislove-Wilson crawl one of the few openly downloadable multi-seller marketplace price panels, sampled every 25 minutes for the top 20 sellers. Absence of a licence means default copyright applies, and the content is scraped Amazon listing data, so commercial use would need the authors' permission and a view on Amazon's terms. Algorithmic sellers win the Buy Box more often 'at all ranks except for the top one', which supports the claim's 'even when not cheapest'.
- 来源：Chen, Mislove & Wilson (2016), An Empirical Analysis of Algorithmic Pricing on Amazon Marketplace, Proceedings of WWW 2016 — https://mislove.org/publications/Amazon-WWW.pdf
- 许可：Conference paper; no licence or data-release statement found in the text I searched (not stated).
- 在模拟器里的用法：Parameter (b) and (d) for marketplace rivals on popular items: for a best-seller the winning price changes more than twice a week for half of products, so a small set of algorithmic rivals should re-price daily or faster and track the lowest or the dominant seller's price. For (d): on a marketplace the cheapest offer wins the default purchase slot only a bit over half the time; seller rating and fulfilment also matter.
- 局限：Best-sellers only (authors note more sellers and somewhat lower prices than random products). 2014-2015. Buy Box counts include small price jitter. The 82% figure is a cited trade estimate, not measured in the paper. Not relevant to sales through the firm's own store.

### dispersion-C20 · Fast-fashion and branded goods: prices fixed over a short product life

- 核验：已更正（下面是更正后的说法）
- 结论：Table 6 of NBER WP 18563 (weekly data, Oct 2008-May 2013, 85 countries). Product duration in weeks, mean / median: World, all stores 24 / 13 (Apple 36 / 26, IKEA 54 / 41, H&M 12 / 10, Zara 11 / 12); United States, all stores 37 / 15 (Apple 46 / 31, IKEA 78 / 52, H&M 12 / 10, Zara 11 / 11). Percent of products with any price change: World, all products 15 (Apple 27, IKEA 25, H&M 12, Zara 7), 59 for products with at least 12 months of data, 64 for at least 24 months; United States, all products 23 (Apple 32, IKEA 38, H&M 21, Zara 3), 57 and 62. So the 37-week mean and 15-week median are United States figures, while the 15% share with any price change is the worldwide figure; the US equivalent is 23%.
- 核验者备注：The claim mixes a US duration with a world price-change share. The retailer-level percentages the researcher saw only second-hand (23% US, 21% H&M, 3% Zara) are confirmed directly in Table 6, row (iv). In the US, 79% of H&M products and 97% of Zara products never change price, over a mean life of 11-12 weeks. Section 4.1 text also confirms IKEA goods last 78 weeks in the US against about one quarter for the apparel firms, and that more than half of goods with over 12 months of data change price at least once. The Gorodnichenko-Sheremirov-Talavera Table 5 figures (31.0% and 42.4% constant-price share for single-seller apparel) are also confirmed. Copyright line: '(c) 2012 by Alberto Cavallo, Brent Neiman, and Roberto Rigobon. All rights reserved'; no data-availability statement found in the text.
- 来源：Cavallo, Neiman & Rigobon (2014), Currency Unions, Product Introductions, and the Real Exchange Rate, QJE; NBER Working Paper 18563, section 4.1; cross-reference in Gorodnichenko, Sheremirov & Talavera (2018) Table 5 — https://www.nber.org/system/files/working_papers/w18563/w18563.pdf
- 许可：NBER working paper, author copyright. Data availability and terms not checked (not stated in the section read).
- 在模拟器里的用法：Apparel-specific rule for brand-owned rivals: a large share of apparel items keep one price for their whole life of about one season (median 15 weeks) and adjustment happens through product replacement and end-of-season markdown rather than weekly re-pricing. Use a per-product never-changes probability of roughly 0.3-0.4 for single-seller apparel and far higher for vertically integrated brands.
- 局限：Four vertically integrated global brands that set one price per country; not multi-seller competition. The retailer-level percentages (21%, 3%, 23%) are seen only as cited by another paper; I confirmed the 15% and the durations in the text but could not read the table values cleanly.

### 这个方向没找到可靠来源的

- Baye, Morgan & Scholten (2004, J. Industrial Economics) full text: not opened. The Kelley working-paper link is dead, the publisher is paywalled and web.archive.org was unreachable from this environment. The gap-versus-number-of-sellers numbers therefore rest on the abstract and the authors' own handbook summary, which use different bins.
- Anderson & Simester (2003) full text: not opened (publisher paywall and bot block; no author copy found). The size of the 9-ending effect is unverified; only direction and moderators are confirmed.
- Brynjolfsson & Smith (2000) full text: not opened; only the repository abstract and a third-party table were seen.
- openICPSR replication package for Gorodnichenko & Talavera (project 113002): page returned HTTP 403, so licence, redistribution and commercial-use terms are unknown. If open, it would be the best microdata for fitting weekly rival-price processes for electronics.
- Share of time on discount and typical depth for online apparel, toys and phone accessories over a normal year: no credible open source found. Available evidence is filter-identified short sales on a 2010-2012 comparison feed (about 2% of weeks), offline CPI 1998-2005 (apparel 34.5% of months), one supermarket's sale flags, and a vendor's holiday-peak depths. These differ by more than a factor of ten and none measures strikethrough or coupon discounts in a current web store.
- Cross-seller dispersion and price-change frequency specifically for phone cases, cables and chargers: not found. The nearest are the broad Electronics category in Gorodnichenko-Sheremirov-Talavera and electronics categories pooled in Gorodnichenko-Talavera, both dominated by higher-ticket items.
- Shape of the cross-product price distribution within a single category (for example a log-normal fit for toys or apparel): not found. Only pooled all-category percentiles and log moments exist (C05). Coad (2009, J. Evolutionary Economics) on product price distributions is paywalled and no open copy was found, so it was not used.
- Click or sales share by price rank beyond the lowest-price jump (for example share going to second and third cheapest): no table found in the sources opened.
- Post-2018 peer-reviewed evidence on cross-seller dispersion and re-pricing frequency among third-party marketplace sellers in the US: none found with open access in this pass; the most recent marketplace source is 2014-2015 data.
- Landed unit cost, import unit values and gross margins (item 3 of the brief) were outside this angle and were not researched here.
- Licence terms for the Billion Prices Project online-offline dataset on the project website and for the Kilts-Nielsen panel were not opened; entries say so.

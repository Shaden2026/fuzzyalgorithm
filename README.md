# 🧬 نظام التوصيات الجيني الضبابي — E-Commerce Genetic Fuzzy Recommender

> تطبيق عملي لبحث: **"Optimization of E-commerce Product Recommendation Algorithm Based on User Behavior"**  
> Ji, Y., Chen, L., & Xiong, R. (2024). DOI: [10.12694/scpe.v25i5.3072](https://doi.org/10.12694/scpe.v25i5.3072)

---

## 📋 نظرة عامة

هذا المشروع يطبّق **خوارزمية جينية ضبابية (Genetic Fuzzy Algorithm)** لتحسين توصيات المنتجات في المتاجر الإلكترونية، بناءً على سلوك المستخدم الحقيقي.

### مميزات النظام
- ✅ تجميع ضبابي (Fuzzy Clustering) للمستخدمين
- ✅ تحسين بالخوارزمية الجينية (40 جيل × 30 حل)
- ✅ واجهة ويب تفاعلية متكاملة
- ✅ تحليل بيانات حقيقية (HW_Data_S25)

---
## Authors

```
| الاسم بالعربي    | اسم المستخدم      | الشعبة |
| ---------------- | ----------------- | ------ |
| شادن حديفة       | Shaden_197579     | C2     |
| إيناس خلف        | enas_221811       | C1     |
| كريم زهرة        | kareem_222480     | C1     |
| عبدالرحمن سنوبره | abdulrhman_191226 | C2     |
| بتول قنوص        | batoul_189730     | —      |
| آية الأجرد       | aya_247428        | C1     |
| مجد البيرقدار    | majd_181705       | —      |

```
## 📁 هيكل المشروع



---

## 🔬 الخوارزمية

### 1. بناء مصفوفة التفاعل
```python
Score = viewed × 0.2 + clicked × 0.5 + purchased × 1.0 + (rating - 1) / 4
```

### 2. التجميع الضبابي
```python
μ(x, cᵢ) = exp(−(x − cᵢ)² / 2σ²)
membership = μᵢ / Σμⱼ
```
المجموعات الثلاث:
| المجموعة | متوسط العمر | المستخدمون | معدل الشراء |
|----------|-------------|------------|-------------|
| Young Explorer | 28 | 375 | 19.4% |
| Active Shopper | 43 | 432 | 28.7% |
| Premium Buyer  | 59 | 193 | 27.9% |

### 3. الخوارزمية الجينية
```
population_size = 30
n_generations   = 40
crossover       = single-point
mutation_rate   = 10%
selection       = elitism (top 50%)
```

---

## 📊 البيانات (HW_Data_S25)

| الملف | الحجم | الأعمدة |
|-------|-------|---------|
| users.xlsx | 1,000 صف | user_id, age, country |
| products.xlsx | 500 صف | product_id, category, price |
| ratings.xlsx | 5,000 صف | user_id, product_id, rating |
| behavior_15500.xlsx | 13,500 صف | user_id, product_id, viewed, clicked, purchased |

---

## 🚀 تشغيل المشروع

```bash
# تثبيت المتطلبات
pip install pandas numpy openpyxl

# تشغيل الخوارزمية
python analysis.py

# فتح الواجهة
open index.html
```

---

## 📚 المرجع العلمي

```bibtex
@article{ji2024optimization,
  title={Optimization of E-commerce Product Recommendation Algorithm Based on User Behavior},
  author={Ji, Yifan and Chen, Lan and Xiong, Rui},
  journal={Scalable Computing: Practice and Experience},
  volume={25},
  number={5},
  year={2024},
  doi={10.12694/scpe.v25i5.3072}
}
```

---

## 📈 النتائج

| المجموعة | أفضل لياقة GA | تحسن عن الحالة الأولية |
|----------|--------------|------------------------|
| Young Explorer | 1.4123 | +18.4% |
| Active Shopper | 1.4016 | +5.2% |
| Premium Buyer  | 1.4764 | +14.5% |

---

*مشروع مادة: تحسين التوصيات في التجارة الإلكترونية · HW_Data_S25*
"# fuzzyalgorithm" 

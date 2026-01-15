# Spotify Playlist Reconstruction & Family Recommendation System

**MSc Data Analytics for Business | Machine Learning Group Project**

## 📖 Project Overview
This project addresses two key challenges in the music streaming domain: **classifying unstructured audio data** to reconstruct lost playlist information and **designing a scalable recommendation system** for shared family accounts.

The work was delivered as a capstone for the Machine Learning module at **Kedge Business School**.

### 👥 Team Members
* **Obinna**
* **Aymen**
* **Ahmad**
* **Elizaveta**

---

## 🚀 Part 1: Playlist Reconstruction (Implementation)
**Goal:** Predict missing User and Year labels for a dataset of "corrupted" songs to rebuild 35 original playlists.

### The Pipeline
We utilized a supervised learning approach to map audio features to specific user listening habits.

1.  **Data Processing:** Ingested raw track metadata and audio features (Danceability, Acousticness, Energy, etc.).
2.  **Feature Engineering:**
    * **Normalization:** Applied `StandardScaler` (Mean=0, Std=1) to handle varying scales of audio data.
    * **Feature Selection:** Used `SelectKBest` with **ANOVA F-value** to isolate the top 12 most discriminative features.
3.  **Modeling:**
    * **Algorithm:** Support Vector Machine (SVM).
    * **Kernel:** RBF (Radial Basis Function) to capture non-linear decision boundaries between user tastes.

### Technologies Used
* Python (Pandas, NumPy)
* Scikit-Learn (SVM, Preprocessing)
* Matplotlib/Seaborn (Visualization)

---

## 🧠 Part 2: Context-Aware Family Recommendation System (System Design)
**Goal:** Design a production-ready "Hybrid" recommendation architecture that solves the **"Blended Profile"** problem in Spotify Family accounts (e.g., preventing nursery rhymes from appearing in a parent's Rock mix).

### Proposed Architecture: The "Three-Stage Funnel"
We designed a funnel architecture to filter millions of songs down to a safe, personalized list for a shared environment.

#### 1. Candidate Generation (Broad Retrieval)
* **Model:** Matrix Factorization or Two-Tower Neural Network.
* **Action:** Retrieves ~500 songs based on long-term user history.
* **Why:** Efficiently captures general taste (e.g., "User likes 90s Rock").

#### 2. Contextual Scoring ("The Switch")
* **Model:** Wide & Deep Learning or RNN.
* **Logic:** Re-scores candidates based on real-time signals.
    * *Morning + Headphones* → Boost Focus/Energy.
    * *Evening + Speaker* → Boost Safe/Shared Genres.

#### 3. Family Re-Ranking ("The Safety Net")
* **Model:** Gradient Boosted Trees (XGBoost).
* **Mechanism:** Applies a **"Cross-User Skip Penalty."**
* **Why:** Down-ranks songs that are historically skipped or disliked by *other* active members of the family group.

### Key Features & Metrics
* **Critical Signals:** Device Type (Phone vs. Speaker), Time of Day, Explicit Content Tags.
* **Evaluation Metrics:**
    * **Offline:** Precision@10, Cross-User Dissatisfaction Rate.
    * **Online (A/B Testing):** Session Time on Shared Devices, "Skip Rate" during family hours.

---

## 🛠️ Installation & Usage

### Prerequisites
* Python 3.8+
* Jupyter Notebook or Google Colab

### Setup
1. Clone the repository:
   ```bash
   git clone [https://github.com/Obi-chuks/Spotify-Playlist-Reconstruction-.git](https://github.com/Obi-chuks/Spotify-Playlist-Reconstruction-.git)

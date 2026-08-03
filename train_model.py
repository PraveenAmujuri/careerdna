print("TRAIN SCRIPT STARTED")
import numpy as np
import json
import pickle
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers

os.makedirs('model', exist_ok=True)
print("=" * 60)
print("  CareerDNA v2 — ANN Model Training")
print("=" * 60)

# ── Skill Feature Space (45 comprehensive modern 2026 skills) ───────────
SKILLS = [
    "python", "java", "javascript", "c++", "sql", "git",
    "html", "css", "machine learning", "deep learning",
    "tensorflow", "pytorch", "nlp", "react", "node",
    "docker", "kubernetes", "aws", "linux", "bash",
    "statistics", "mathematics", "data analysis",
    "networking", "security", "agile", "rest api",
    "flutter", "kotlin", "microservices",
    "fastapi", "next.js", "typescript", "tailwind", "mlops",
    "cuda", "transformers", "llm", "rag", "vector dbs",
    "golang", "rust", "terraform", "spark", "kafka"
]
N_FEATURES = len(SKILLS)
SKILL_IDX  = {s: i for i, s in enumerate(SKILLS)}

# ── Experience-Tiered Career Definitions ────────────────────────────────
CAREER_PROFILES = {
    "AI/ML Engineer": {
        "foundational": ["python", "math", "statistics", "data analysis", "git", "sql"],
        "core":         ["machine learning", "deep learning", "tensorflow", "pytorch", "fastapi", "docker"],
        "advanced":     ["cuda", "transformers", "llm", "rag", "mlops", "microservices"],
        "stacks": [
            ["python", "pytorch", "cuda", "transformers", "llm", "rag", "fastapi", "docker"],
            ["python", "tensorflow", "machine learning", "deep learning", "docker", "rest api"]
        ]
    },
    "Data Scientist": {
        "foundational": ["python", "statistics", "mathematics", "sql", "data analysis", "git"],
        "core":         ["machine learning", "scikit-learn", "data analysis", "rest api"],
        "advanced":     ["spark", "deep learning", "nlp", "kafka", "aws"],
        "stacks": [
            ["python", "sql", "statistics", "data analysis", "machine learning", "git"],
            ["python", "sql", "spark", "mathematics", "statistics", "data analysis"]
        ]
    },
    "Full Stack Developer": {
        "foundational": ["html", "css", "javascript", "git", "sql", "rest api"],
        "core":         ["react", "node", "typescript", "tailwind", "express", "postgresql"],
        "advanced":     ["next.js", "docker", "aws", "microservices", "kubernetes"],
        "stacks": [
            ["javascript", "html", "css", "react", "node", "sql", "git", "rest api", "docker"],
            ["javascript", "typescript", "react", "next.js", "tailwind", "sql", "docker"]
        ]
    },
    "Backend Engineer": {
        "foundational": ["python", "java", "sql", "git", "linux", "rest api"],
        "core":         ["fastapi", "docker", "bash", "networking", "postgresql"],
        "advanced":     ["microservices", "kubernetes", "kafka", "golang", "aws", "terraform"],
        "stacks": [
            ["python", "fastapi", "sql", "docker", "microservices", "rest api", "git"],
            ["java", "sql", "git", "linux", "rest api", "docker", "microservices", "kafka"],
            ["golang", "sql", "microservices", "docker", "kubernetes", "rest api"]
        ]
    },
    "Frontend Developer": {
        "foundational": ["javascript", "html", "css", "git", "rest api"],
        "core":         ["react", "typescript", "tailwind", "vite"],
        "advanced":     ["next.js", "node", "figma", "micro-frontends"],
        "stacks": [
            ["javascript", "html", "css", "react", "git", "tailwind"],
            ["javascript", "typescript", "react", "next.js", "tailwind", "git"]
        ]
    },
    "DevOps Engineer": {
        "foundational": ["linux", "bash", "git", "networking", "python"],
        "core":         ["docker", "kubernetes", "ci/cd", "aws"],
        "advanced":     ["terraform", "ansible", "microservices", "golang"],
        "stacks": [
            ["linux", "bash", "aws", "docker", "kubernetes", "terraform", "git"],
            ["linux", "bash", "git", "docker", "kubernetes", "python", "networking"]
        ]
    },
    "Cloud Architect": {
        "foundational": ["cloud", "linux", "networking", "git", "python", "bash"],
        "core":         ["aws", "docker", "security"],
        "advanced":     ["terraform", "kubernetes", "architecture", "microservices"],
        "stacks": [
            ["aws", "linux", "networking", "docker", "kubernetes", "terraform", "python"],
            ["cloud", "aws", "linux", "networking", "security", "terraform"]
        ]
    },
    "Cybersecurity Analyst": {
        "foundational": ["networking", "linux", "bash", "security", "python", "sql"],
        "core":         ["wireshark", "nmap", "siem", "cryptography"],
        "advanced":     ["penetration testing", "kali", "metasploit", "zero trust"],
        "stacks": [
            ["networking", "linux", "security", "python", "sql", "bash"],
            ["networking", "linux", "security", "cryptography", "python"]
        ]
    },
    "Mobile Developer": {
        "foundational": ["git", "java", "kotlin", "swift", "rest api"],
        "core":         ["flutter", "react native", "dart", "firebase"],
        "advanced":     ["mobile architecture", "ci/cd mobile", "sqlite"],
        "stacks": [
            ["kotlin", "flutter", "javascript", "git", "rest api"],
            ["java", "kotlin", "git", "rest api", "firebase"]
        ]
    },
    "MLOps Engineer": {
        "foundational": ["python", "linux", "bash", "git", "machine learning"],
        "core":         ["docker", "kubernetes", "mlops", "aws", "fastapi"],
        "advanced":     ["terraform", "ray", "cuda", "transformers", "microservices"],
        "stacks": [
            ["python", "machine learning", "docker", "kubernetes", "linux", "aws", "git", "mlops"],
            ["python", "mlops", "docker", "fastapi", "kubernetes", "terraform"]
        ]
    },
    "Data Engineer": {
        "foundational": ["python", "sql", "git", "linux", "bash"],
        "core":         ["spark", "docker", "aws", "data analysis"],
        "advanced":     ["kafka", "hadoop", "snowflake", "bigquery"],
        "stacks": [
            ["python", "sql", "linux", "docker", "aws", "bash", "spark"],
            ["python", "sql", "spark", "kafka", "docker", "data analysis"]
        ]
    },
    "NLP Engineer": {
        "foundational": ["python", "machine learning", "statistics", "git"],
        "core":         ["nlp", "deep learning", "pytorch", "transformers"],
        "advanced":     ["llm", "rag", "vector dbs", "cuda", "fastapi"],
        "stacks": [
            ["python", "machine learning", "deep learning", "pytorch", "nlp", "statistics", "transformers"],
            ["python", "nlp", "transformers", "llm", "rag", "vector dbs", "pytorch"]
        ]
    },
    "Research Scientist": {
        "foundational": ["python", "mathematics", "statistics", "linear algebra", "git"],
        "core":         ["deep learning", "machine learning", "pytorch"],
        "advanced":     ["cuda", "transformers", "llm", "c++"],
        "stacks": [
            ["python", "deep learning", "mathematics", "statistics", "machine learning", "pytorch", "cuda"]
        ]
    },
    "Product Manager": {
        "foundational": ["agile", "git", "data analysis", "rest api"],
        "core":         ["sql", "scrum", "user research"],
        "advanced":     ["strategy", "metrics", "product analytics"],
        "stacks": [
            ["sql", "agile", "rest api", "javascript", "data analysis"]
        ]
    }
}

CAREER_NAMES = list(CAREER_PROFILES.keys())
N_CLASSES    = len(CAREER_NAMES)

print(f"  Careers:   {N_CLASSES}")
print(f"  Features:  {N_FEATURES} skills")

# ── Realistic Synthetic Dataset Generation ───────────────────
np.random.seed(42)
N_SAMPLES_PER_CAREER = 250
X_list, y_list = [], []

for career_idx, (career_name, profile) in enumerate(CAREER_PROFILES.items()):
    foundational = profile.get("foundational", [])
    core         = profile.get("core", [])
    advanced     = profile.get("advanced", [])
    stacks       = profile.get("stacks", [])

    for i in range(N_SAMPLES_PER_CAREER):
        vec = np.zeros(N_FEATURES, dtype=np.float32)
        
        # Determine experience tier for this synthetic engineer
        # 0 = Student, 1 = Junior, 2 = Mid, 3 = Senior
        exp_tier = i % 4
        
        # Pick one tech stack variation
        stack = stacks[i % len(stacks)]
        
        # 1. Foundational skills: High probability across all tiers
        for s in foundational:
            if s in SKILL_IDX:
                prob = np.random.uniform(0.7, 1.0) if exp_tier >= 1 else np.random.uniform(0.5, 0.9)
                vec[SKILL_IDX[s]] = prob

        # 2. Core skills: High probability for Junior/Mid/Senior, moderate for Student
        for s in core + stack:
            if s in SKILL_IDX:
                prob = np.random.uniform(0.7, 1.0) if exp_tier >= 1 else np.random.uniform(0.2, 0.6)
                vec[SKILL_IDX[s]] = max(vec[SKILL_IDX[s]], prob)

        # 3. Advanced skills: High for Mid/Senior, low/zero for Student/Junior
        for s in advanced:
            if s in SKILL_IDX:
                if exp_tier >= 2:
                    vec[SKILL_IDX[s]] = max(vec[SKILL_IDX[s]], np.random.uniform(0.6, 1.0))
                elif exp_tier == 1:
                    vec[SKILL_IDX[s]] = max(vec[SKILL_IDX[s]], np.random.uniform(0.1, 0.4))
                # Student (exp_tier==0) stays zero/low for advanced skills

        # 4. Realistic natural noise (1-3 random extra skills)
        for _ in range(np.random.randint(0, 3)):
            rand_idx = np.random.randint(0, N_FEATURES)
            if vec[rand_idx] == 0:
                vec[rand_idx] = np.random.uniform(0.05, 0.25)

        X_list.append(vec)
        y_list.append(career_idx)

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.int32)
print(f"  Dataset:   {len(X)} realistic engineer samples")

# ── Feature Normalisation — MinMaxScaler ─────────────────────
scaler   = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
print(f"  Normalised: MinMaxScaler -> [0, 1]")

# ── Train / Val / Test Split (70 / 15 / 15) ──────────────────
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X_scaled, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp)
print(f"  Split:     Train={len(X_tr)} | Val={len(X_val)} | Test={len(X_test)}")

# ── ANN Model Definition ──────────────────────────────────────
tf.random.set_seed(42)

inp = keras.Input(shape=(N_FEATURES,), name='skill_input')

# Hidden Layer 1: Dense(128) + BatchNorm + ReLU + Dropout(0.3)
x = layers.Dense(128, kernel_regularizer=regularizers.l2(0.001))(inp)
x = layers.BatchNormalization()(x)
x = layers.Activation('relu')(x)
x = layers.Dropout(0.30)(x)

# Hidden Layer 2: Dense(64) + BatchNorm + ReLU + Dropout(0.2)
x = layers.Dense(64, kernel_regularizer=regularizers.l2(0.001))(x)
x = layers.BatchNormalization()(x)
x = layers.Activation('relu')(x)
x = layers.Dropout(0.20)(x)

# Hidden Layer 3: Dense(32) + ReLU
x = layers.Dense(32)(x)
x = layers.Activation('relu')(x)

# Output Layer: Softmax → probability over N_CLASSES careers
out = layers.Dense(N_CLASSES, activation='softmax', name='career_output')(x)

model = keras.Model(inputs=inp, outputs=out)
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(f"\n  Architecture:")
print(f"    Input({N_FEATURES}) -> Dense(128)+BN+ReLU+Drop(0.3)")
print(f"                       -> Dense(64)+BN+ReLU+Drop(0.2)")
print(f"                       -> Dense(32)+ReLU")
print(f"                       -> Output({N_CLASSES}, Softmax)")
print(f"    Parameters: {model.count_params():,}")

# ── Callbacks ─────────────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=0),
    keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-5, verbose=0),
]

# ── Train ─────────────────────────────────────────────────────
print(f"\n  Training (max 150 epochs, early stopping)...")
history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── Evaluate ─────────────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"\n  Test Accuracy: {test_acc*100:.1f}%")
print(f"  Test Loss:     {test_loss:.4f}")
print(f"  Epochs run:    {len(history.history['loss'])}")

# ── Save ─────────────────────────────────────────────────────
model.save('model/career_model')
with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

hist = history.history
with open('model/training_history.json', 'w') as f:
    json.dump({
        'epochs':       list(range(1, len(hist['loss'])+1)),
        'loss':         [float(v) for v in hist['loss']],
        'val_loss':     [float(v) for v in hist['val_loss']],
        'accuracy':     [float(v) for v in hist['accuracy']],
        'val_accuracy': [float(v) for v in hist['val_accuracy']],
    }, f)

with open('model/metadata.json', 'w') as f:
    json.dump({
        'n_features':    N_FEATURES,
        'n_classes':     N_CLASSES,
        'career_names':  CAREER_NAMES,
        'skill_index':   SKILL_IDX,
        'test_accuracy': round(float(test_acc) * 100, 1),
        'test_loss':     round(float(test_loss), 4),
        'total_params':  model.count_params(),
        'architecture':  [
            {'layer': 'Input',   'neurons': N_FEATURES, 'activation': '-'},
            {'layer': 'Dense 1', 'neurons': 128, 'activation': 'ReLU + BatchNorm + Dropout(0.3)'},
            {'layer': 'Dense 2', 'neurons': 64,  'activation': 'ReLU + BatchNorm + Dropout(0.2)'},
            {'layer': 'Dense 3', 'neurons': 32,  'activation': 'ReLU'},
            {'layer': 'Output',  'neurons': N_CLASSES, 'activation': 'Softmax'},
        ]
    }, f)

print(f"\n  Saved: model/career_model")
print(f"  Saved: model/scaler.pkl")
print(f"  Saved: model/training_history.json")
print(f"  Saved: model/metadata.json")
print(f"\n{'='*60}")
print(f"  Done! Now run: python app.py")
print(f"{'='*60}")

# ============================================================
#  SMART MEDICAL CHATBOT — Fast, Knowledge-Rich, No ML Model
#  Uses a comprehensive medical knowledge base for instant
#  responses without loading an expensive LLM.
# ============================================================

import re
import random
from datetime import datetime


class MedicalChatbot:
    """A fast, rule-based medical chatbot with rich knowledge
    about lung diseases, X-ray findings, and symptoms.
    No external model required — instant responses."""

    def __init__(self):
        self.history = []
        self.user_name = None
        self._build_knowledge_base()

    def _build_knowledge_base(self):
        """Build the comprehensive medical knowledge base."""

        # ── Detailed disease knowledge ──
        self.diseases = {
            "covid": {
                "name": "COVID-19 Pneumonia",
                "description": (
                    "COVID-19 is caused by the SARS-CoV-2 virus and can lead to viral pneumonia. "
                    "On chest X-rays, COVID-19 typically presents as bilateral ground-glass opacities (GGOs), "
                    "often peripheral and lower-lobe predominant. In severe cases, consolidation and "
                    "crazy-paving pattern may appear. The disease can progress rapidly."
                ),
                "symptoms": [
                    "Persistent dry cough", "High fever (>100.4°F / 38°C)",
                    "Severe shortness of breath", "Loss of taste and smell",
                    "Fatigue and body aches", "Chest tightness or pain",
                    "Headache", "Sore throat"
                ],
                "xray_findings": [
                    "Bilateral ground-glass opacities (GGOs)",
                    "Peripheral distribution pattern",
                    "Lower lobe predominance",
                    "Consolidation in advanced stages",
                    "Crazy-paving pattern (rare)",
                    "Air bronchograms"
                ],
                "treatment": [
                    "Antiviral therapy (e.g., Remdesivir, Paxlovid)",
                    "Supplemental oxygen for hypoxia",
                    "Prone positioning for ARDS",
                    "Corticosteroids (Dexamethasone) for severe cases",
                    "Anticoagulation for thrombosis prevention",
                    "Supportive care and hydration"
                ],
                "prevention": [
                    "Vaccination (mRNA or viral vector vaccines)",
                    "Wearing masks in crowded places",
                    "Hand hygiene and sanitization",
                    "Social distancing",
                    "Adequate ventilation indoors"
                ]
            },
            "pneumonia": {
                "name": "Pneumonia",
                "description": (
                    "Pneumonia is an infection of the lung parenchyma caused by bacteria, viruses, "
                    "or fungi. It causes inflammation and fluid accumulation in the alveoli, "
                    "leading to impaired gas exchange. Bacterial pneumonia (e.g., Streptococcus pneumoniae) "
                    "is the most common form and typically affects one lobe (lobar pneumonia)."
                ),
                "symptoms": [
                    "Productive cough with yellow/green sputum",
                    "High fever with chills and rigors",
                    "Sharp chest pain (pleuritic)",
                    "Shortness of breath",
                    "Rapid breathing (tachypnea)",
                    "Fatigue and malaise",
                    "Night sweats"
                ],
                "xray_findings": [
                    "Lobar or segmental consolidation",
                    "Air bronchograms within consolidated areas",
                    "Pleural effusion (fluid collection)",
                    "Interstitial infiltrates (viral pneumonia)",
                    "Silhouette sign (obscured cardiac border)",
                    "Costophrenic angle blunting"
                ],
                "treatment": [
                    "Antibiotics (Amoxicillin, Azithromycin, Levofloxacin)",
                    "Antivirals for viral pneumonia",
                    "Oxygen therapy if SpO2 < 94%",
                    "Chest physiotherapy",
                    "Adequate hydration and rest",
                    "Hospitalization for severe cases"
                ],
                "prevention": [
                    "Pneumococcal vaccination",
                    "Influenza vaccination (yearly)",
                    "Good hand hygiene",
                    "Avoiding smoking",
                    "Proper nutrition and exercise"
                ]
            },
            "tuberculosis": {
                "name": "Tuberculosis (TB)",
                "description": (
                    "Tuberculosis is a chronic infectious disease caused by Mycobacterium tuberculosis. "
                    "It primarily affects the lungs (pulmonary TB) but can spread to other organs. "
                    "TB spreads through airborne droplets and is a major global health concern, "
                    "especially in developing countries. Latent TB can reactivate years later."
                ),
                "symptoms": [
                    "Chronic cough lasting more than 3 weeks",
                    "Coughing up blood (hemoptysis)",
                    "Night sweats",
                    "Unexplained weight loss",
                    "Low-grade fever",
                    "Loss of appetite",
                    "Chest pain",
                    "Fatigue"
                ],
                "xray_findings": [
                    "Upper lobe cavitary lesions",
                    "Fibronodular infiltrates",
                    "Hilar lymphadenopathy",
                    "Miliary pattern (tiny nodules throughout lungs)",
                    "Pleural effusion",
                    "Ghon complex (primary TB)",
                    "Calcified granulomas"
                ],
                "treatment": [
                    "DOTS therapy (Directly Observed Treatment, Short-course)",
                    "First-line drugs: Isoniazid, Rifampicin, Pyrazinamide, Ethambutol",
                    "Treatment duration: 6-9 months minimum",
                    "Drug susceptibility testing",
                    "MDR-TB requires second-line drugs",
                    "Nutritional support"
                ],
                "prevention": [
                    "BCG vaccination (especially in children)",
                    "Contact tracing and screening",
                    "Proper ventilation in living spaces",
                    "Early detection and treatment",
                    "Infection control in healthcare settings"
                ]
            },
            "pneumothorax": {
                "name": "Pneumothorax",
                "description": (
                    "Pneumothorax occurs when air leaks into the space between the lung and chest wall "
                    "(pleural space), causing partial or complete lung collapse. It can be spontaneous "
                    "(primary or secondary), traumatic, or iatrogenic. Tension pneumothorax is a "
                    "medical emergency where pressure builds up and compresses the heart."
                ),
                "symptoms": [
                    "Sudden sharp chest pain",
                    "Sudden shortness of breath",
                    "Rapid heart rate (tachycardia)",
                    "Decreased breath sounds on affected side",
                    "Cyanosis (bluish skin) in severe cases",
                    "Hypotension in tension pneumothorax",
                    "Tracheal deviation (tension type)"
                ],
                "xray_findings": [
                    "Visible pleural line with no lung markings beyond",
                    "Hyperlucency on affected side",
                    "Lung collapse (partial or complete)",
                    "Mediastinal shift (tension pneumothorax)",
                    "Deep sulcus sign on supine films",
                    "Subcutaneous emphysema (air under skin)"
                ],
                "treatment": [
                    "Observation for small pneumothorax (<20%)",
                    "Needle aspiration for moderate cases",
                    "Chest tube insertion (tube thoracostomy)",
                    "Needle decompression for tension pneumothorax",
                    "Pleurodesis for recurrent cases",
                    "Surgery (VATS) for persistent air leak"
                ],
                "prevention": [
                    "Smoking cessation",
                    "Avoiding scuba diving with lung disease",
                    "Careful with central line insertion",
                    "Managing underlying lung diseases",
                    "Avoiding high-altitude pressure changes"
                ]
            },
            "normal": {
                "name": "Normal Chest X-ray",
                "description": (
                    "A normal chest X-ray shows clear lung fields without any consolidation, masses, "
                    "or pleural disease. The heart size is normal (cardiothoracic ratio < 0.5), "
                    "costophrenic angles are sharp, and the mediastinal structures appear normal. "
                    "The trachea is midline and both hemidiaphragms are clearly visualized."
                ),
                "symptoms": [],
                "xray_findings": [
                    "Clear, translucent lung fields bilaterally",
                    "Normal cardiac silhouette (CTR < 0.5)",
                    "Sharp costophrenic angles",
                    "Midline trachea",
                    "Normal hilar structures",
                    "Intact bony thorax"
                ],
                "treatment": [
                    "No treatment needed",
                    "Continue routine health checkups",
                    "Maintain healthy lifestyle"
                ],
                "prevention": [
                    "Regular exercise",
                    "Balanced nutrition",
                    "Avoid smoking and pollution",
                    "Annual health checkups",
                    "Vaccination schedules"
                ]
            }
        }

        # ── General Q&A for app-related queries ──
        self.general_qa = {
            "gradcam": (
                "**Grad-CAM (Gradient-weighted Class Activation Mapping)** is an AI explainability technique. "
                "It uses the gradients flowing into the last convolutional layer of the CNN to produce a "
                "heatmap that highlights the most important regions for the model's prediction. In our app, "
                "the heatmap is **masked to show only lung regions** — so you see exactly where in the lungs "
                "the AI found signs of disease."
            ),
            "accuracy": (
                "Our model uses **ResNet-101 with transfer learning** trained on a curated dataset of "
                "chest X-rays across 5 categories: COVID, Normal, Pneumonia, Pneumothorax, and Tuberculosis. "
                "The model achieves high accuracy with CLAHE-enhanced preprocessing and advanced augmentation. "
                "However, AI predictions should always be validated by a qualified radiologist."
            ),
            "how_it_works": (
                "Here's how the system works:\n"
                "1️⃣ **Upload** a chest X-ray image\n"
                "2️⃣ **CLAHE Enhancement** improves image contrast\n"
                "3️⃣ **ResNet-101 CNN** analyzes the image and predicts the condition\n"
                "4️⃣ **Grad-CAM** generates a heatmap showing what the AI focused on\n"
                "5️⃣ **Lung Masking** ensures the heatmap only covers the lung area\n"
                "6️⃣ **Results** are shown with confidence scores and clinical info\n"
                "7️⃣ **PDF Report** can be downloaded for medical records"
            ),
            "model": (
                "We use **ResNet-101**, a deep convolutional neural network with 101 layers, "
                "pre-trained on ImageNet and fine-tuned for chest X-ray classification. It uses "
                "transfer learning to extract rich features from medical images. The model classifies "
                "X-rays into 5 categories: COVID, Normal, Pneumonia, Pneumothorax, and Tuberculosis."
            ),
            "clahe": (
                "**CLAHE (Contrast Limited Adaptive Histogram Equalization)** is an image preprocessing "
                "technique that enhances the contrast of X-ray images. It divides the image into small "
                "tiles and applies histogram equalization locally, which dramatically improves visibility "
                "of lung structures and pathological findings in chest X-rays."
            ),
        }

        # ── Greeting patterns ──
        self.greetings = {
            "hi": "Hello! 👋 I'm your AI Medical Assistant. Ask me about lung diseases, X-ray findings, symptoms, or how this system works!",
            "hello": "Hey there! 😊 I'm here to help with lung disease questions. What would you like to know?",
            "hey": "Hi! 👋 How can I help you today? I can answer questions about COVID, Pneumonia, TB, Pneumothorax, and more!",
            "good morning": "Good morning! ☀️ Ready to help with your lung health questions. What would you like to know?",
            "good evening": "Good evening! 🌙 I'm your AI Medical Assistant. Feel free to ask anything about lung diseases!",
            "thanks": "You're welcome! 😊 Let me know if you have any more questions about lung health.",
            "thank you": "Happy to help! 🙏 Don't hesitate to ask if you need more information.",
            "bye": "Goodbye! 👋 Take care of your health. Remember, this tool is for educational purposes — always consult a doctor!",
        }

    def ask(self, user_input: str) -> str:
        """Process the user's question and return an intelligent response."""
        user_input = user_input.strip()
        if not user_input:
            return "Please type your question. I can help with lung diseases, X-ray analysis, and symptoms! 🫁"

        lower = user_input.lower()

        # Store in history
        self.history.append({"role": "user", "content": user_input, "time": datetime.now()})

        # ── Check greetings first ──
        for key, response in self.greetings.items():
            if key in lower:
                self._add_response(response)
                return response

        # ── Check for disease queries ──
        for disease_key, info in self.diseases.items():
            if disease_key in lower or info["name"].lower() in lower:
                response = self._handle_disease_query(lower, disease_key, info)
                self._add_response(response)
                return response

        # ── Check general Q&A ──
        qa_triggers = {
            "gradcam": ["grad-cam", "gradcam", "heatmap", "attention map", "overlay"],
            "accuracy": ["accuracy", "how accurate", "performance", "reliable"],
            "how_it_works": ["how does it work", "how it works", "explain the system", "how does this app", "process"],
            "model": ["model", "resnet", "cnn", "neural network", "deep learning", "architecture"],
            "clahe": ["clahe", "contrast", "preprocessing", "enhance", "image processing"],
        }
        for qa_key, triggers in qa_triggers.items():
            if any(t in lower for t in triggers):
                response = self.general_qa[qa_key]
                self._add_response(response)
                return response

        # ── Symptom-related queries ──
        symptom_keywords = ["symptom", "cough", "fever", "breath", "chest pain",
                           "blood", "weight loss", "night sweat", "fatigue", "sputum"]
        if any(s in lower for s in symptom_keywords):
            response = self._handle_symptom_query(lower)
            self._add_response(response)
            return response

        # ── X-ray related queries ──
        xray_keywords = ["x-ray", "xray", "scan", "image", "radiograph", "chest film"]
        if any(x in lower for x in xray_keywords):
            response = (
                "This system analyzes **chest X-ray images** using a deep learning model (ResNet-101). "
                "Simply upload a posteroanterior (PA) chest X-ray and the AI will:\n\n"
                "🔍 Classify it into one of 5 categories\n"
                "🎯 Show a Grad-CAM heatmap of affected areas\n"
                "📊 Display confidence scores for each condition\n"
                "📄 Generate a professional PDF report\n\n"
                "For best results, upload a clear, high-resolution X-ray image."
            )
            self._add_response(response)
            return response

        # ── Lung-related queries ──
        lung_keywords = ["lung", "pulmonary", "respiratory", "breathing", "alveoli", "bronchi"]
        if any(l in lower for l in lung_keywords):
            response = (
                "The **lungs** are the primary organs of respiration. This AI system can detect 5 lung conditions:\n\n"
                "🦠 **COVID-19** — Viral pneumonia with ground-glass opacities\n"
                "✅ **Normal** — Healthy, clear lung fields\n"
                "🔥 **Pneumonia** — Bacterial/viral lung infection\n"
                "💨 **Pneumothorax** — Collapsed lung due to air leak\n"
                "🫁 **Tuberculosis** — Chronic mycobacterial infection\n\n"
                "Ask about any specific condition for detailed information!"
            )
            self._add_response(response)
            return response

        # ── Comparison queries ──
        if "vs" in lower or "difference" in lower or "compare" in lower:
            response = self._handle_comparison(lower)
            self._add_response(response)
            return response

        # ── Fallback ──
        response = (
            "I specialize in **lung disease diagnosis** and **chest X-ray analysis**. "
            "Here are some things you can ask me:\n\n"
            "💡 _\"What is Pneumonia?\"_\n"
            "💡 _\"COVID symptoms\"_\n"
            "💡 _\"How does Grad-CAM work?\"_\n"
            "💡 _\"TB vs Pneumonia\"_\n"
            "💡 _\"What does a normal X-ray look like?\"_\n"
            "💡 _\"How accurate is this system?\"_\n\n"
            "Feel free to ask any lung health question! 🫁"
        )
        self._add_response(response)
        return response

    def _add_response(self, response: str):
        """Add bot response to history."""
        self.history.append({"role": "assistant", "content": response, "time": datetime.now()})

    def _handle_disease_query(self, lower: str, disease_key: str, info: dict) -> str:
        """Handle detailed disease queries."""
        # Check if asking about specific aspects
        if any(w in lower for w in ["symptom", "sign", "feel", "how do i know"]):
            if info["symptoms"]:
                symptoms_list = "\n".join([f"• {s}" for s in info["symptoms"]])
                return f"**{info['name']} — Symptoms & Signs:**\n\n{symptoms_list}"
            else:
                return f"A **{info['name']}** means no disease symptoms were detected. The lungs appear healthy! ✅"

        if any(w in lower for w in ["x-ray", "xray", "finding", "look like", "appear", "radiology"]):
            findings = "\n".join([f"• {f}" for f in info["xray_findings"]])
            return f"**{info['name']} — X-ray Findings:**\n\n{findings}"

        if any(w in lower for w in ["treat", "cure", "medicine", "drug", "therapy", "management"]):
            treatments = "\n".join([f"• {t}" for t in info["treatment"]])
            return f"**{info['name']} — Treatment & Management:**\n\n{treatments}"

        if any(w in lower for w in ["prevent", "avoid", "protect", "risk", "safe"]):
            prevention = "\n".join([f"• {p}" for p in info["prevention"]])
            return f"**{info['name']} — Prevention:**\n\n{prevention}"

        # Default: give overview
        return (
            f"**{info['name']}**\n\n"
            f"{info['description']}\n\n"
            f"You can ask me about:\n"
            f"• _{info['name']} symptoms_\n"
            f"• _{info['name']} X-ray findings_\n"
            f"• _{info['name']} treatment_\n"
            f"• _{info['name']} prevention_"
        )

    def _handle_symptom_query(self, lower: str) -> str:
        """Handle symptom-related queries."""
        results = []
        for key, info in self.diseases.items():
            if key == "normal":
                continue
            for symptom in info["symptoms"]:
                if any(word in symptom.lower() for word in lower.split() if len(word) > 3):
                    results.append((info["name"], symptom))

        if results:
            lines = []
            seen = set()
            for disease, symptom in results:
                if disease not in seen:
                    seen.add(disease)
                    disease_symptoms = [s for d, s in results if d == disease]
                    lines.append(f"**{disease}:** {', '.join(disease_symptoms[:3])}")
            return "Based on the symptoms you mentioned, these conditions may be relevant:\n\n" + "\n".join(lines)

        return (
            "Common lung disease symptoms include:\n\n"
            "• 🤒 **Fever** — COVID, Pneumonia, TB\n"
            "• 😮‍💨 **Shortness of breath** — All lung conditions\n"
            "• 🤧 **Cough** — Pneumonia, TB, COVID\n"
            "• 🩸 **Hemoptysis (blood in cough)** — TB\n"
            "• ⚡ **Sudden chest pain** — Pneumothorax\n\n"
            "Tell me a specific symptom for more detail!"
        )

    def _handle_comparison(self, lower: str) -> str:
        """Handle comparison queries between diseases."""
        found = []
        for key in self.diseases:
            if key in lower:
                found.append(key)

        if len(found) >= 2:
            d1 = self.diseases[found[0]]
            d2 = self.diseases[found[1]]
            return (
                f"**{d1['name']} vs {d2['name']}:**\n\n"
                f"📋 **{d1['name']}:**\n{d1['description'][:150]}...\n\n"
                f"📋 **{d2['name']}:**\n{d2['description'][:150]}...\n\n"
                f"🔬 **Key X-ray Difference:**\n"
                f"• {d1['name']}: {d1['xray_findings'][0]}\n"
                f"• {d2['name']}: {d2['xray_findings'][0]}"
            )

        return (
            "I can compare these lung conditions for you:\n\n"
            "Try asking:\n"
            "• _\"COVID vs Pneumonia\"_\n"
            "• _\"TB vs Pneumonia\"_\n"
            "• _\"Pneumothorax vs Pneumonia\"_"
        )

    def get_suggested_questions(self) -> list:
        """Return context-aware suggested questions."""
        return [
            "What is Pneumonia?",
            "COVID vs Pneumonia",
            "TB symptoms",
            "How does Grad-CAM work?",
            "What does a normal X-ray look like?",
            "How accurate is this system?",
            "Pneumothorax treatment",
            "COVID prevention tips",
        ]

    def clear_history(self):
        """Clear conversation history."""
        self.history.clear()

# Ghalib Medical Assistant

A clinic and hospital management application built with Python and Streamlit, combining AI-assisted clinical documentation with patient record management and administrative tools.

Ghalib is designed to help organise clinical workflows, from recording consultations to maintaining patient histories and tracking laboratory results.

## Features

### AI-Assisted Clinical Documentation
- Supports both **Urdu and English**, including Pakistani conversational speech and mixed-language input.
- Uses Faster-Whisper for local speech-to-text transcription.
- Generates structured clinical summaries from recorded or entered consultations.
- Extracts relevant information such as symptoms, diagnoses, medications, allergies, and follow-up instructions.
- Helps convert conversational clinical notes into clearer medical English.
- Allows staff to review and edit extracted information before saving it.

### Patient Management
- Create and maintain patient records.
- View patient consultation histories and medical timelines.
- Track medications, allergies, and chronic conditions.
- Manage follow-up appointments and patient status.
- Access patient records through a dedicated patient portal.

### Laboratory Processing
- Extract laboratory information from text-based PDFs, scanned documents, and images.
- Use AI-assisted processing to organise extracted laboratory results.
- Review extracted values before adding them to patient records.

### Vitals and Monitoring
- Record patient vitals manually or through voice input.
- Track changes in vital signs over time.
- View trends through charts and visual summaries.

### Staff and Access Management
- Role-based access for administrators, doctors, nurses, and technicians.
- Permission controls for sensitive operations.
- Staff management and department configuration.
- Login protection with temporary lockouts after repeated failed attempts.

### Administration and Data Management
- Dashboard with patient, consultation, staff, and follow-up statistics.
- Audit logs for important system activities.
- Automatic database backups.
- Backup restoration with a safety backup before replacing existing data.
- QR-code support for patient portal access.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | User interface |
| SQLite | Local database |
| Faster-Whisper | Speech-to-text transcription |
| Groq API | AI-assisted processing |
| Llama 3.3 70B Versatile | Text-based AI tasks |
| Llama 4 Scout | Image-based AI processing |
| PyMuPDF and pypdf | PDF processing |
| Pandas | Data handling |
| Altair | Data visualisation |
| ReportLab | PDF generation |
| qrcode | QR-code generation |
| Deep Translator | Translation |

## How It Works

Ghalib combines local processing with external AI services.

1. A consultation can be recorded or entered manually.
2. Recorded audio is transcribed locally using Faster-Whisper.
3. The resulting text can be processed using the Groq API to generate summaries and extract structured clinical information.
4. Staff review the generated information before saving it.
5. Patient records, laboratory results, vitals, and follow-ups are maintained in a local SQLite database.

Speech transcription is handled locally. AI-assisted summarisation, structured extraction, translation, and relevant laboratory processing use external services where applicable.

## Installation and Setup

### Requirements

- Python 3.10 or later
- Windows recommended for the included launcher
- An NVIDIA GPU with compatible CUDA support for the application's current Faster-Whisper configuration
- A valid Groq API key for AI-assisted features

### 1. Clone the Repository

```bash
git clone https://github.com/abdulrehmanoncaffeine/ghalib_medical_assistant.git
cd ghalib_medical_assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the API Key

Create a `.env` file in the project's root directory:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your own valid API key.

**Do not commit your `.env` file or expose your API key publicly.**

### 5. Run the Application

On Windows, use:

```bash
run.bat
```

Alternatively:

```bash
streamlit run app.py
```

The application will open in your browser.

## Data Storage

Ghalib stores application data locally:

- `ghalib_medical.db` — SQLite database
- `audio_records/` — Audio recordings
- `backups/` — Database backups

The application creates automatic backups and retains a limited number of recent backups.

Although the database and recordings are stored locally, information processed through external AI services may be sent to those services. Avoid using real patient information unless the necessary privacy, security, and legal requirements have been addressed.

## Important Notes

- The default administrator account is created with the name `Super Admin` and PIN `1234`. Change the default credentials before using the application beyond local testing.
- The current speech-to-text configuration uses CUDA and FP16, so a compatible NVIDIA GPU is required.
- A valid Groq API key is required for features that depend on the Groq API.
- This project is an educational software project. It has not been certified or clinically validated and is not intended to replace professional medical judgement or a properly secured clinical information system.

---

*Where conversations become clinical records.*

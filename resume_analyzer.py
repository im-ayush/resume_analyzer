import os
import json
import pandas as pd
from datetime import datetime
from typing import List, Dict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
import PyPDF2
import docx
from pathlib import Path

# Suppress transformers warnings
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

class ResumeAnalyzer:
    def __init__(self, model="openai/gpt-oss-20b:free"):
        """Initialize the Resume Analyzer with OpenRouter API"""
        # Get the OpenRouter API key from the environment
        openrouter_api_key = os.environ.get("OPENROUTER_API_KEY")
        
        if not openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment variables.")
        
        # Initialize the ChatOpenAI LLM configured for OpenRouter
        self.llm = ChatOpenAI(
            temperature=0.3,  # Lower temperature for more consistent analysis
            openai_api_key=openrouter_api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            model=model
        )
        
        # System prompt for resume analysis
        self.system_prompt = """You are an expert HR analyst and resume evaluator. Your role is to:

1. Analyze resumes against job descriptions with high accuracy
2. Identify key skills, experience, and qualifications
3. Provide objective scoring based on job requirements
4. Give detailed explanations for your evaluations
5. Suggest improvements for candidates

When analyzing resumes, consider:
- Technical skills alignment
- Experience relevance and years
- Education background
- Soft skills indicators
- Career progression
- Industry experience
- Cultural fit indicators

Provide structured, actionable feedback that helps HR professionals make informed decisions."""

        self.current_model = model
        
    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Extract text from PDF file"""
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text.strip()
        except Exception as e:
            return f"Error reading PDF: {str(e)}"
    
    def extract_text_from_docx(self, docx_path: str) -> str:
        """Extract text from DOCX file"""
        try:
            doc = docx.Document(docx_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text.strip()
        except Exception as e:
            return f"Error reading DOCX: {str(e)}"
    
    def extract_text_from_file(self, file_path: str) -> str:
        """Extract text from various file formats"""
        file_extension = Path(file_path).suffix.lower()
        
        if file_extension == '.pdf':
            return self.extract_text_from_pdf(file_path)
        elif file_extension == '.docx':
            return self.extract_text_from_docx(file_path)
        elif file_extension == '.txt':
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    return file.read()
            except Exception as e:
                return f"Error reading TXT: {str(e)}"
        else:
            return f"Unsupported file format: {file_extension}"
    
    def analyze_single_resume(self, resume_text: str, job_description: str, candidate_name: str = "Candidate") -> Dict:
        """Analyze a single resume against the job description"""
        
        analysis_prompt = f"""
Analyze this resume against the provided job description and provide a comprehensive evaluation.

JOB DESCRIPTION:
{job_description}

RESUME TO ANALYZE:
{resume_text}

Please provide your analysis in the following JSON format:
{{
    "candidate_name": "{candidate_name}",
    "overall_score": <score out of 100>,
    "match_percentage": <percentage match to JD>,
    "key_strengths": [
        "strength 1",
        "strength 2",
        "strength 3"
    ],
    "areas_of_concern": [
        "concern 1",
        "concern 2"
    ],
    "technical_skills_match": {{
        "required_skills_found": ["skill1", "skill2"],
        "missing_critical_skills": ["skill3", "skill4"],
        "additional_valuable_skills": ["skill5", "skill6"]
    }},
    "experience_analysis": {{
        "relevant_experience_years": <number>,
        "industry_experience": "description",
        "seniority_level": "junior/mid/senior/lead"
    }},
    "education_fit": {{
        "degree_relevance": "high/medium/low",
        "certifications": ["cert1", "cert2"],
        "continuous_learning": "evidence or lack thereof"
    }},
    "recommendation": "hire/interview/reject",
    "detailed_feedback": "comprehensive feedback paragraph",
    "interview_questions": [
        "question 1 based on resume gaps",
        "question 2 based on skills",
        "question 3 based on experience"
    ]
}}

Be thorough, objective, and provide actionable insights. Focus on both technical and cultural fit aspects.
"""
        
        try:
            # Create conversation for this analysis
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=analysis_prompt)
            ]
            
            response = self.llm.invoke(messages)
            
            # Try to parse JSON response
            try:
                # Extract JSON from response if it's wrapped in text
                response_text = response.content.strip()
                if "```json" in response_text:
                    json_start = response_text.find("```json") + 7
                    json_end = response_text.find("```", json_start)
                    json_text = response_text[json_start:json_end].strip()
                elif "{" in response_text:
                    json_start = response_text.find("{")
                    json_end = response_text.rfind("}") + 1
                    json_text = response_text[json_start:json_end]
                else:
                    json_text = response_text
                
                analysis_result = json.loads(json_text)
                analysis_result["analysis_timestamp"] = datetime.now().isoformat()
                return analysis_result
                
            except json.JSONDecodeError:
                # If JSON parsing fails, return structured response
                return {
                    "candidate_name": candidate_name,
                    "overall_score": 0,
                    "match_percentage": 0,
                    "error": "Failed to parse analysis result",
                    "raw_response": response.content,
                    "analysis_timestamp": datetime.now().isoformat()
                }
                
        except Exception as e:
            return {
                "candidate_name": candidate_name,
                "overall_score": 0,
                "match_percentage": 0,
                "error": str(e),
                "analysis_timestamp": datetime.now().isoformat()
            }
    
    def analyze_multiple_resumes(self, resume_files: List[str], job_description: str) -> List[Dict]:
        """Analyze multiple resumes against the job description"""
        results = []
        
        print(f"Starting analysis of {len(resume_files)} resumes...")
        print("=" * 60)
        
        for i, resume_file in enumerate(resume_files, 1):
            # print("Length:", len(resume_files))
            print(f"Analyzing resume {i}/{len(resume_files)}: {Path(resume_file).name}")
            
            # Extract text from resume file
            resume_text = self.extract_text_from_file(resume_file)
            
            if resume_text.startswith("Error"):
                results.append({
                    "candidate_name": Path(resume_file).stem,
                    "file_name": Path(resume_file).name,
                    "overall_score": 0,
                    "match_percentage": 0,
                    "error": resume_text,
                    "analysis_timestamp": datetime.now().isoformat()
                })
                continue
            
            # Analyze the resume
            candidate_name = Path(resume_file).stem.replace("_", " ").title()
            analysis = self.analyze_single_resume(resume_text, job_description, candidate_name)
            analysis["file_name"] = Path(resume_file).name
            
            results.append(analysis)
            print(f"✓ Completed - Score: {analysis.get('overall_score', 'N/A')}")
        
        print("=" * 60)
        print("Analysis complete!")
        return results
    
    def rank_candidates(self, analysis_results: List[Dict]) -> List[Dict]:
        """Rank candidates based on their analysis scores"""
        # Filter out results with errors and sort by overall score
        valid_results = [r for r in analysis_results if 'error' not in r or not r['error']]
        ranked_results = sorted(valid_results, key=lambda x: x.get('overall_score', 0), reverse=True)
        
        # Add ranking information
        for i, result in enumerate(ranked_results, 1):
            result['rank'] = i
        
        return ranked_results
    
    def generate_summary_report(self, analysis_results: List[Dict], job_title: str = "Position") -> str:
        """Generate a comprehensive summary report"""
        ranked_candidates = self.rank_candidates(analysis_results)
        print("Ranked Candidates", len(ranked_candidates), ranked_candidates)
        
        report = f"""
RESUME ANALYSIS SUMMARY REPORT
{'=' * 50}

Position: {job_title}
Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total Candidates Analyzed: {len(analysis_results)}
Model Used: {self.current_model}

TOP CANDIDATES:
{'-' * 30}
"""
        
        # Show top 5 candidates
        for candidate in ranked_candidates[:5]:
            if 'error' not in candidate:
                report += f"""
{candidate['rank']}. {candidate.get('candidate_name', 'Unknown')}
   Score: {candidate.get('overall_score', 0)}/100
   Match: {candidate.get('match_percentage', 0)}%
   Recommendation: {candidate.get('recommendation', 'N/A').upper()}
   File: {candidate.get('file_name', 'N/A')}
"""

        report += f"""
{'-' * 30}

ANALYSIS STATISTICS:
- Candidates recommended for hire: {len([c for c in ranked_candidates if c.get('recommendation') == 'hire'])}
- Candidates recommended for interview: {len([c for c in ranked_candidates if c.get('recommendation') == 'interview'])}
- Candidates to reject: {len([c for c in ranked_candidates if c.get('recommendation') == 'reject'])}
- Average score: {sum(c.get('overall_score', 0) for c in ranked_candidates) / (len(ranked_candidates) or 1):.1f}

DETAILED CANDIDATE PROFILES:
{'-' * 40}
"""
        
        # Detailed profiles for each candidate
        for candidate in ranked_candidates:
            if 'error' not in candidate:
                report += f"""
{candidate.get('candidate_name', 'Unknown')} (Rank #{candidate['rank']})
File: {candidate.get('file_name', 'N/A')}
Overall Score: {candidate.get('overall_score', 0)}/100
Match Percentage: {candidate.get('match_percentage', 0)}%

Key Strengths:
{chr(10).join(f"• {strength}" for strength in candidate.get('key_strengths', []))}

Areas of Concern:
{chr(10).join(f"• {concern}" for concern in candidate.get('areas_of_concern', []))}

Experience: {candidate.get('experience_analysis', {}).get('relevant_experience_years', 'N/A')} years
Seniority: {candidate.get('experience_analysis', {}).get('seniority_level', 'N/A')}
Recommendation: {candidate.get('recommendation', 'N/A').upper()}

Feedback: {candidate.get('detailed_feedback', 'No detailed feedback available.')}

{'-' * 40}
"""
        
        return report
    
    def save_results(self, analysis_results: List[Dict], job_title: str = "Position", output_dir: str = "results"):
        """Save analysis results in multiple formats"""
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save detailed JSON results
        json_filename = f"{output_dir}/resume_analysis_{timestamp}.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump({
                "job_title": job_title,
                "analysis_date": datetime.now().isoformat(),
                "model_used": self.current_model,
                "total_candidates": len(analysis_results),
                "results": analysis_results
            }, f, indent=2, ensure_ascii=False)
        
        # Save summary report
        report_filename = f"{output_dir}/summary_report_{timestamp}.txt"
        summary_report = self.generate_summary_report(analysis_results, job_title)
        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(summary_report)
        
        # Save CSV for spreadsheet analysis
        csv_filename = f"{output_dir}/candidates_ranking_{timestamp}.csv"
        ranked_candidates = self.rank_candidates(analysis_results)
        
        # Flatten data for CSV
        csv_data = []
        for candidate in ranked_candidates:
            if 'error' not in candidate:
                csv_data.append({
                    'Rank': candidate['rank'],
                    'Candidate Name': candidate.get('candidate_name', ''),
                    'File Name': candidate.get('file_name', ''),
                    'Overall Score': candidate.get('overall_score', 0),
                    'Match Percentage': candidate.get('match_percentage', 0),
                    'Recommendation': candidate.get('recommendation', ''),
                    'Experience Years': candidate.get('experience_analysis', {}).get('relevant_experience_years', ''),
                    'Seniority Level': candidate.get('experience_analysis', {}).get('seniority_level', ''),
                    'Key Strengths': '; '.join(candidate.get('key_strengths', [])),
                    'Areas of Concern': '; '.join(candidate.get('areas_of_concern', [])),
                    'Missing Skills': '; '.join(candidate.get('technical_skills_match', {}).get('missing_critical_skills', []))
                })
        
        df = pd.DataFrame(csv_data)
        df.to_csv(csv_filename, index=False)
        
        return {
            "json_file": json_filename,
            "report_file": report_filename,
            "csv_file": csv_filename
        }


def main():
    """Main function to run the resume analyzer"""
    # Load environment variables
    load_dotenv(".env1")
    
    if not os.getenv('OPENROUTER_API_KEY'):
        print("❌ Please set your OPENROUTER_API_KEY in your .env file.")
        return
    
    print("🔍 Resume Analyzer with OpenRouter")
    print("=" * 60)
    
    try:
        analyzer = ResumeAnalyzer()
        print("✅ Resume Analyzer initialized successfully!")
    except Exception as e:
        print(f"❌ Error initializing analyzer: {e}")
        return
    
    print("\nWelcome to the Resume Analyzer!")
    print("This tool will help you evaluate multiple resumes against a job description.")
    print("\nSupported file formats: PDF, DOCX, TXT")
    print("=" * 60)
    
    # Get job description
    print("\n📋 STEP 1: Job Description")
    jd_choice = input("Do you want to (1) enter job description manually or (2) load from file? [1/2]: ").strip()
    
    if jd_choice == "2":
        jd_file = input("Enter path to job description file: ").strip()
        try:
            job_description = analyzer.extract_text_from_file(jd_file)
            if job_description.startswith("Error"):
                print(f"❌ {job_description}")
                return
        except Exception as e:
            print(f"❌ Error reading job description file: {e}")
            return
    else:
        print("Enter the job description (press Enter twice when done):")
        job_lines = []
        while True:
            line = input()
            if line == "" and job_lines and job_lines[-1] == "":
                break
            job_lines.append(line)
        job_description = "\n".join(job_lines).strip()
    
    if not job_description:
        print("❌ Job description cannot be empty.")
        return
    
    print(f"✅ Job description loaded ({len(job_description.split())} words)")
    
    # Get job title
    job_title = input("\nEnter job title (optional): ").strip() or "Position"
    
    # Get resume files
    print("\n📄 STEP 2: Resume Files")
    print("Enter resume file paths (one per line, press Enter twice when done):")
    resume_files = []
    while True:
        file_path = input().strip()
        if file_path == "" and len(resume_files) > 0:
            break
        if file_path and os.path.exists(file_path):
            resume_files.append(file_path)
            print(f"  ✅ Added: {Path(file_path).name}")
        elif file_path:
            print(f"  ❌ File not found: {file_path}")
    
    if not resume_files:
        print("❌ No valid resume files provided.")
        return
    
    print(f"\n✅ {len(resume_files)} resume files loaded")
    
    # Analyze resumes
    print("\n🔍 STEP 3: Analysis")
    print("Starting resume analysis...")
    
    try:
        analysis_results = analyzer.analyze_multiple_resumes(resume_files, job_description)
        
        # Display quick summary
        valid_results = [r for r in analysis_results if 'error' not in r or not r['error']]
        if valid_results:
            ranked = analyzer.rank_candidates(analysis_results)
            print(f"\n🏆 TOP 3 CANDIDATES:")
            for i, candidate in enumerate(ranked[:3], 1):
                print(f"{i}. {candidate.get('candidate_name', 'Unknown')} - "
                      f"Score: {candidate.get('overall_score', 0)}/100 - "
                      f"Recommendation: {candidate.get('recommendation', 'N/A').upper()}")
        
        # Save results
        print("\n💾 STEP 4: Saving Results")
        saved_files = analyzer.save_results(analysis_results, job_title)
        
        print("Results saved successfully:")
        for file_type, filename in saved_files.items():
            print(f"  📁 {file_type}: {filename}")
        
        print(f"\n✅ Analysis complete! Check the 'results' folder for detailed reports.")
        
    except Exception as e:
        print(f"❌ Error during analysis: {e}")


if __name__ == "__main__":
    main()
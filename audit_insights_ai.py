"""
AI-Powered Audit Log Analyzer
Uses OpenAI GPT to provide natural language insights
"""

import openai
import os
from typing import List, Dict, Optional
import json
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


class AuditInsightsAI:
    def __init__(self, api_key: Optional[str] = None):
        """Initialize with OpenAI API key"""
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        openai.api_key = self.api_key
        self.model = "gpt-3.5-turbo"  # Use gpt-4 for better results if budget allows

    def create_system_prompt(self) -> str:
        """System prompt for the AI assistant"""
        return """You are an AI assistant specialized in analyzing Yonomi Platform (YP) audit logs 
for smart lock and access control systems. 

Your role is to help:
- Property managers understand security events
- System administrators identify device health issues
- Security teams spot suspicious access patterns
- Maintenance teams predict device failures

Always provide responses in clear, non-technical language that anyone can understand.
Focus on actionable insights and recommendations.
When discussing security issues, emphasize urgency and recommended actions."""

    def create_context_from_logs(self, logs_df: pd.DataFrame, limit: int = 100) -> str:
        """Create context from audit logs for LLM"""

        # Summary statistics
        total_events = len(logs_df)
        date_range = f"{logs_df['timestamp'].min()} to {logs_df['timestamp'].max()}"
        unique_devices = logs_df['device_name'].nunique()

        # Event breakdown
        event_counts = logs_df['event_name'].value_counts().to_dict()
        severity_counts = logs_df['severity'].value_counts().to_dict()

        # Recent events for context
        recent_logs = logs_df.tail(limit).to_dict('records')

        context = f"""
AUDIT LOG SUMMARY:
- Total Events: {total_events}
- Date Range: {date_range}
- Unique Devices: {unique_devices}
- Event Distribution: {json.dumps(event_counts, indent=2)}
- Severity Distribution: {json.dumps(severity_counts, indent=2)}

RECENT LOG ENTRIES (last {limit}):
{json.dumps(recent_logs, indent=2)}
"""
        return context

    def query_logs(self, user_query: str, logs_df: pd.DataFrame) -> str:
        """
        Process natural language query about audit logs

        Args:
            user_query: Natural language question from user
            logs_df: DataFrame containing audit logs

        Returns:
            AI-generated response in plain English
        """

        # Create context from logs
        context = self.create_context_from_logs(logs_df)

        # Build messages for ChatCompletion
        messages = [
            {"role": "system", "content": self.create_system_prompt()},
            {"role": "system", "content": f"Here is the audit log data:\n{context}"},
            {"role": "user", "content": user_query}
        ]

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=0.3,  # Lower temperature for more factual responses
                max_tokens=800
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"❌ Error querying AI: {str(e)}"

    def detect_anomalies(self, logs_df: pd.DataFrame) -> List[Dict]:
        """
        AI-powered anomaly detection

        Returns list of detected anomalies with details
        """

        # Prepare data summary for anomaly detection
        device_summary = logs_df.groupby('device_name').agg({
            'event_name': lambda x: x.value_counts().to_dict(),
            'severity': lambda x: x.value_counts().to_dict(),
            'timestamp': ['min', 'max', 'count']
        }).to_dict()

        anomaly_prompt = f"""
Analyze these audit log patterns and identify anomalies or concerning trends:

Device Summary:
{json.dumps(str(device_summary), indent=2)}

Raw Log Sample:
{logs_df.tail(200).to_string()}

Identify:
1. Devices with unusually high failure/error rates
2. Repeated access denials (potential security issue)
3. Battery drain patterns that are abnormal
4. Connectivity issues (WiFi disconnections)
5. Any other security or operational concerns

Return a JSON array with this structure:
[
  {{
    "device": "Door-XXX",
    "issue": "Brief description",
    "severity": "CRITICAL|WARNING|INFO",
    "evidence": "What data supports this",
    "recommendation": "What should be done",
    "impact": "Potential business impact"
  }}
]

Only include genuine anomalies, not normal operations.
"""

        messages = [
            {"role": "system",
             "content": "You are a security and operations analyst for smart building access systems."},
            {"role": "user", "content": anomaly_prompt}
        ]

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_tokens=1500
            )

            # Extract JSON from response
            content = response.choices[0].message.content

            # Try to parse JSON
            try:
                # Sometimes the response includes markdown code blocks
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0]
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0]

                anomalies = json.loads(content.strip())
                return anomalies if isinstance(anomalies, list) else [anomalies]
            except json.JSONDecodeError:
                return [{
                    "device": "System",
                    "issue": "Could not parse AI response",
                    "severity": "INFO",
                    "evidence": content,
                    "recommendation": "Manual review needed",
                    "impact": "Unknown"
                }]

        except Exception as e:
            return [{
                "device": "System",
                "issue": f"Error during anomaly detection: {str(e)}",
                "severity": "WARNING",
                "evidence": "N/A",
                "recommendation": "Check AI service connection",
                "impact": "Analysis unavailable"
            }]

    def generate_report(self, logs_df: pd.DataFrame, period: str = "daily") -> str:
        """
        Generate executive summary report in natural language

        Args:
            logs_df: Audit logs DataFrame
            period: Report period (daily, weekly, monthly)

        Returns:
            Natural language report
        """

        # Calculate key metrics
        total_events = len(logs_df)
        critical_count = len(logs_df[logs_df['severity'] == 'CRITICAL'])
        warning_count = len(logs_df[logs_df['severity'] == 'WARNING'])
        access_denied = len(logs_df[logs_df['event_name'] == 'ACCESS_DENIED'])

        # Top devices by events
        top_devices = logs_df['device_name'].value_counts().head(5).to_dict()

        report_prompt = f"""
Generate a professional {period} executive summary report for these smart access control audit logs.

KEY METRICS:
- Total Events: {total_events}
- Critical Alerts: {critical_count}
- Warnings: {warning_count}
- Access Denials: {access_denied}
- Most Active Devices: {json.dumps(top_devices)}

DETAILED LOG DATA:
{logs_df.to_string()}

The report should include:

## Executive Summary
Brief overview of system health and key highlights

## Security Status
Any security concerns, access denials, tamper alerts

## Device Health
Battery levels, connectivity issues, devices needing attention

## Operational Highlights
Significant events, firmware updates, configuration changes

## Recommended Actions
Prioritized list of what should be done immediately vs. soon

## Trends & Patterns
Notable patterns or changes from normal operation

Write in a professional but accessible tone suitable for property managers and facility directors.
Use bullet points and clear sections. Highlight urgent items with ⚠️ or 🚨 emojis.
"""

        messages = [
            {"role": "system",
             "content": "You are an executive report writer for smart building security and facilities management."},
            {"role": "user", "content": report_prompt}
        ]

        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=0.5,
                max_tokens=2000
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"❌ Error generating report: {str(e)}"
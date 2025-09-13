"""
PDF report generation for meeting summaries
"""
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.charts.barcharts import VerticalBarChart
from datetime import datetime
import os
from typing import Dict, List

class MeetingReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self.custom_styles = self._create_custom_styles()
    
    def _create_custom_styles(self):
        """Create custom paragraph styles"""
        styles = {}
        
        # Title style
        styles['custom_title'] = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.HexColor('#2C3E50')
        )
        
        # Subtitle style
        styles['custom_subtitle'] = ParagraphStyle(
            'CustomSubtitle',
            parent=self.styles['Heading2'],
            fontSize=16,
            spaceAfter=12,
            textColor=colors.HexColor('#34495E')
        )
        
        # Body text style
        styles['custom_body'] = ParagraphStyle(
            'CustomBody',
            parent=self.styles['Normal'],
            fontSize=11,
            spaceAfter=6,
            leading=14
        )
        
        return styles
    
    def create_score_chart(self, participant_scores: Dict, chart_type: str = 'bar') -> Drawing:
        """Create a chart for participant scores"""
        drawing = Drawing(400, 200)
        
        if chart_type == 'bar':
            chart = VerticalBarChart()
            chart.x = 50
            chart.y = 50
            chart.height = 125
            chart.width = 300
            
            participants = list(participant_scores.keys())
            topic_scores = [participant_scores[p]['avg_topic_relevance'] for p in participants]
            novelty_scores = [participant_scores[p]['avg_novelty'] for p in participants]
            
            chart.data = [topic_scores, novelty_scores]
            chart.categoryAxis.categoryNames = participants
            chart.bars[0].fillColor = colors.HexColor('#3498DB')
            chart.bars[1].fillColor = colors.HexColor('#E74C3C')
            
            drawing.add(chart)
        
        return drawing
    
    def create_contribution_pie_chart(self, participant_scores: Dict) -> Drawing:
        """Create a pie chart for contribution percentages"""
        drawing = Drawing(300, 300)
        
        pie = Pie()
        pie.x = 50
        pie.y = 50
        pie.width = 200
        pie.height = 200
        
        participants = list(participant_scores.keys())
        contributions = [participant_scores[p]['contribution_percent'] for p in participants]
        
        pie.data = contributions
        pie.labels = participants
        pie.slices.strokeWidth = 0.5
        
        # Color scheme
        colors_list = [
            colors.HexColor('#3498DB'),
            colors.HexColor('#E74C3C'),
            colors.HexColor('#2ECC71'),
            colors.HexColor('#F39C12'),
            colors.HexColor('#9B59B6'),
            colors.HexColor('#1ABC9C')
        ]
        
        for i, color in enumerate(colors_list[:len(participants)]):
            pie.slices[i].fillColor = color
        
        drawing.add(pie)
        return drawing
    
    def generate_report(self, summary_data: Dict, output_path: str) -> bool:
        """Generate comprehensive PDF report"""
        try:
            doc = SimpleDocTemplate(
                output_path,
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=18
            )
            
            story = []
            
            # Title Page
            story.extend(self._create_title_page(summary_data))
            story.append(PageBreak())
            
            # Executive Summary
            story.extend(self._create_executive_summary(summary_data))
            story.append(PageBreak())
            
            # Participant Analysis
            story.extend(self._create_participant_analysis(summary_data))
            story.append(PageBreak())
            
            # Conversation Flow
            story.extend(self._create_conversation_flow(summary_data))
            story.append(PageBreak())
            
            # Appendix
            story.extend(self._create_appendix(summary_data))
            
            # Build PDF
            doc.build(story)
            return True
            
        except Exception as e:
            print(f"Error generating PDF report: {e}")
            return False
    
    def _create_title_page(self, summary_data: Dict) -> List:
        """Create title page content"""
        story = []
        
        # Title
        title = Paragraph("Meeting Evaluation Report", self.custom_styles['custom_title'])
        story.append(title)
        story.append(Spacer(1, 0.5*inch))
        
        # Meeting info
        meeting_info = f"""
        <b>Meeting Topic:</b> {summary_data.get('meeting_topic', 'N/A')}<br/>
        <b>Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}<br/>
        <b>Duration:</b> {summary_data.get('duration_minutes', 0)} minutes<br/>
        <b>Total Sentences:</b> {summary_data.get('total_sentences', 0)}<br/>
        <b>Participants:</b> {len(summary_data.get('participants', {}))}<br/>
        """
        
        info_para = Paragraph(meeting_info, self.custom_styles['custom_body'])
        story.append(info_para)
        story.append(Spacer(1, 1*inch))
        
        # Add contribution chart
        if summary_data.get('participants'):
            chart_title = Paragraph("Contribution Distribution", self.custom_styles['custom_subtitle'])
            story.append(chart_title)
            
            contribution_chart = self.create_contribution_pie_chart(summary_data['participants'])
            story.append(contribution_chart)
        
        return story
    
    def _create_executive_summary(self, summary_data: Dict) -> List:
        """Create executive summary section"""
        story = []
        
        title = Paragraph("Executive Summary", self.custom_styles['custom_title'])
        story.append(title)
        story.append(Spacer(1, 0.3*inch))
        
        # Key metrics
        participants = summary_data.get('participants', {})
        if participants:
            avg_topic_relevance = sum(p['avg_topic_relevance'] for p in participants.values()) / len(participants)
            avg_novelty = sum(p['avg_novelty'] for p in participants.values()) / len(participants)
            
            summary_text = f"""
            This meeting evaluation report analyzes the contributions of {len(participants)} participants 
            across {summary_data.get('total_sentences', 0)} sentences. 
            
            <b>Key Findings:</b><br/>
            • Average topic relevance score: {avg_topic_relevance:.2f}/10<br/>
            • Average novelty score: {avg_novelty:.2f}/10<br/>
            • Most active participant: {max(participants.keys(), key=lambda x: participants[x]['contribution_percent'])}<br/>
            • Highest topic relevance: {max(participants.keys(), key=lambda x: participants[x]['avg_topic_relevance'])}<br/>
            • Most novel contributions: {max(participants.keys(), key=lambda x: participants[x]['avg_novelty'])}<br/>
            """
            
            summary_para = Paragraph(summary_text, self.custom_styles['custom_body'])
            story.append(summary_para)
        
        return story
    
    def _create_participant_analysis(self, summary_data: Dict) -> List:
        """Create detailed participant analysis"""
        story = []
        
        title = Paragraph("Participant Analysis", self.custom_styles['custom_title'])
        story.append(title)
        story.append(Spacer(1, 0.3*inch))
        
        participants = summary_data.get('participants', {})
        
        # Create summary table
        table_data = [['Participant', 'Sentences', 'Topic Relevance', 'Novelty', 'Contribution %']]
        
        for participant_id, data in participants.items():
            table_data.append([
                participant_id,
                str(data['total_sentences']),
                f"{data['avg_topic_relevance']:.2f}/10",
                f"{data['avg_novelty']:.2f}/10",
                f"{data['contribution_percent']:.1f}%"
            ])
        
        table = Table(table_data)
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#34495E')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(table)
        story.append(Spacer(1, 0.5*inch))
        
        # Add scores chart
        if participants:
            chart_title = Paragraph("Score Comparison", self.custom_styles['custom_subtitle'])
            story.append(chart_title)
            
            scores_chart = self.create_score_chart(participants)
            story.append(scores_chart)
        
        return story
    
    def _create_conversation_flow(self, summary_data: Dict) -> List:
        """Create conversation flow section"""
        story = []
        
        title = Paragraph("Conversation Flow", self.custom_styles['custom_title'])
        story.append(title)
        story.append(Spacer(1, 0.3*inch))
        
        # Show top contributions
        participants = summary_data.get('participants', {})
        
        for participant_id, data in participants.items():
            participant_title = Paragraph(f"Top Contributions - {participant_id}", 
                                        self.custom_styles['custom_subtitle'])
            story.append(participant_title)
            
            top_contributions = data.get('top_contributions', [])[:3]
            for i, contribution in enumerate(top_contributions, 1):
                contrib_text = f"""
                <b>{i}.</b> "{contribution['text']}"<br/>
                <i>Topic Score: {contribution['topic_score']}/10, 
                Novelty Score: {contribution['novelty_score']}/10</i>
                """
                
                contrib_para = Paragraph(contrib_text, self.custom_styles['custom_body'])
                story.append(contrib_para)
                story.append(Spacer(1, 0.1*inch))
            
            story.append(Spacer(1, 0.3*inch))
        
        return story
    
    def _create_appendix(self, summary_data: Dict) -> List:
        """Create appendix with detailed data"""
        story = []
        
        title = Paragraph("Appendix", self.custom_styles['custom_title'])
        story.append(title)
        story.append(Spacer(1, 0.3*inch))
        
        # Methodology
        methodology_title = Paragraph("Evaluation Methodology", self.custom_styles['custom_subtitle'])
        story.append(methodology_title)
        
        methodology_text = """
        <b>Topic Relevance (1-10):</b><br/>
        • Direct relationship to meeting topic: 9-10 points<br/>
        • Indirect but meaningful connection: 6-8 points<br/>
        • Minimal connection: 3-5 points<br/>
        • No clear connection: 1-2 points<br/><br/>
        
        <b>Novelty (1-10):</b><br/>
        • Completely new information: 9-10 points<br/>
        • New details on discussed topic: 7-8 points<br/>
        • Some new elements: 5-6 points<br/>
        • Minor variation: 3-4 points<br/>
        • Repetitive content: 1-2 points<br/><br/>
        
        <b>Contribution Percentage:</b><br/>
        Calculated based on the proportion of total words spoken by each participant.
        """
        
        methodology_para = Paragraph(methodology_text, self.custom_styles['custom_body'])
        story.append(methodology_para)
        
        return story

def generate_meeting_report(summary_data: Dict, output_dir: str = "reports") -> str:
    """Generate meeting report and return file path"""
    try:
        # Create reports directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"meeting_report_{timestamp}.pdf"
        output_path = os.path.join(output_dir, filename)
        
        # Generate report
        generator = MeetingReportGenerator()
        success = generator.generate_report(summary_data, output_path)
        
        if success:
            print(f"Report generated successfully: {output_path}")
            return output_path
        else:
            print("Failed to generate report")
            return None
            
    except Exception as e:
        print(f"Error in report generation: {e}")
        return None
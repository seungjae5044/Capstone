#!/usr/bin/env python3
"""
회의 보고서 생성 모듈
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import rcParams
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any
import json

# 한글 폰트 설정
plt.rcParams['font.family'] = ['Arial Unicode MS', 'AppleGothic', 'Malgun Gothic', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class ReportGenerator:
    """회의 보고서 생성기"""
    
    def __init__(self):
        self.output_dir = Path("reports")
        self.output_dir.mkdir(exist_ok=True)
        
    def generate_report(
        self, 
        meeting_data: Dict[str, Any], 
        speaker_stats: Dict[str, Any],
        summary: str
    ) -> str:
        """완전한 회의 보고서 생성"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"meeting_report_{timestamp}"
        
        # 차트 생성
        charts_data = self._generate_charts(speaker_stats, report_filename)
        
        # HTML 보고서 생성
        html_content = self._generate_html_report(
            meeting_data, speaker_stats, summary, charts_data
        )
        
        # HTML 파일 저장
        html_path = self.output_dir / f"{report_filename}.html"
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📄 회의 보고서 생성 완료: {html_path}")
        return str(html_path)
    
    def _generate_charts(self, speaker_stats: Dict[str, Any], filename: str) -> Dict[str, str]:
        """통계 차트 생성"""
        charts = {}
        
        if not speaker_stats:
            return charts
        
        # 데이터 준비
        speakers = list(speaker_stats.keys())
        topic_scores = [stats['avg_topic_relevance'] for stats in speaker_stats.values()]
        novelty_scores = [stats['avg_novelty'] for stats in speaker_stats.values()]
        contributions = [stats['contribution_ratio'] for stats in speaker_stats.values()]
        
        # 색상 설정
        colors = ['#ef4444', '#22c55e', '#3b82f6', '#a855f7', '#06b6d4'][:len(speakers)]
        
        # 1. 주제일치성 막대 차트
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(speakers, topic_scores, color=colors, alpha=0.8)
        ax.set_title('화자별 주제일치성 점수', fontsize=16, fontweight='bold')
        ax.set_ylabel('점수 (1-10)', fontsize=12)
        ax.set_ylim(0, 10)
        
        # 값 표시
        for bar, score in zip(bars, topic_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                   f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        topic_chart_path = self.output_dir / f"{filename}_topic.png"
        plt.savefig(topic_chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        charts['topic'] = str(topic_chart_path)
        
        # 2. 신규성 막대 차트
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(speakers, novelty_scores, color=colors, alpha=0.8)
        ax.set_title('화자별 신규성 점수', fontsize=16, fontweight='bold')
        ax.set_ylabel('점수 (1-10)', fontsize=12)
        ax.set_ylim(0, 10)
        
        for bar, score in zip(bars, novelty_scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                   f'{score:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        novelty_chart_path = self.output_dir / f"{filename}_novelty.png"
        plt.savefig(novelty_chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        charts['novelty'] = str(novelty_chart_path)
        
        # 3. 기여도 파이 차트
        fig, ax = plt.subplots(figsize=(8, 8))
        wedges, texts, autotexts = ax.pie(
            contributions, 
            labels=speakers, 
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            textprops={'fontsize': 12}
        )
        
        ax.set_title('화자별 기여도 (발화 비율)', fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        contribution_chart_path = self.output_dir / f"{filename}_contribution.png"
        plt.savefig(contribution_chart_path, dpi=300, bbox_inches='tight')
        plt.close()
        charts['contribution'] = str(contribution_chart_path)
        
        # 4. 종합 레이더 차트
        if len(speakers) <= 5:  # 화자가 5명 이하일 때만 생성
            fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
            
            categories = ['주제일치성', '신규성', '기여도 (×10)']
            N = len(categories)
            
            angles = [n / float(N) * 2 * np.pi for n in range(N)]
            angles += angles[:1]  # 원형 그래프를 위해 첫 점을 마지막에 추가
            
            for i, speaker in enumerate(speakers):
                values = [
                    speaker_stats[speaker]['avg_topic_relevance'],
                    speaker_stats[speaker]['avg_novelty'],
                    speaker_stats[speaker]['contribution_ratio'] / 10  # 스케일 조정
                ]
                values += values[:1]
                
                ax.plot(angles, values, 'o-', linewidth=2, label=speaker, color=colors[i])
                ax.fill(angles, values, alpha=0.25, color=colors[i])
            
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories)
            ax.set_ylim(0, 10)
            ax.set_title('화자별 종합 성과', fontsize=16, fontweight='bold', pad=20)
            ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
            
            plt.tight_layout()
            radar_chart_path = self.output_dir / f"{filename}_radar.png"
            plt.savefig(radar_chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            charts['radar'] = str(radar_chart_path)
        
        return charts
    
    def _generate_html_report(
        self, 
        meeting_data: Dict[str, Any], 
        speaker_stats: Dict[str, Any],
        summary: str,
        charts: Dict[str, str]
    ) -> str:
        """HTML 보고서 생성"""
        
        # 회의 기본 정보
        config = meeting_data.get('config', {})
        meeting_topic = config.get('meeting_topic', '회의')
        participants = config.get('num_participants', len(speaker_stats))
        
        # 통계 테이블 생성
        stats_table = self._generate_stats_table(speaker_stats)
        
        # 차트 이미지 태그 생성
        chart_images = ""
        for chart_type, path in charts.items():
            chart_images += f'<img src="{Path(path).name}" alt="{chart_type} 차트" style="max-width: 100%; margin: 20px 0;">\n'
        
        html_content = f"""
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>회의 평가 보고서</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background: #f8f9fa;
        }}
        
        .container {{
            max-width: 1000px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }}
        
        .header h1 {{
            margin: 0;
            font-size: 2.5rem;
        }}
        
        .header p {{
            margin: 10px 0 0 0;
            opacity: 0.9;
            font-size: 1.1rem;
        }}
        
        .content {{
            padding: 30px;
        }}
        
        .section {{
            margin-bottom: 40px;
        }}
        
        .section h2 {{
            color: #4a5568;
            border-bottom: 3px solid #667eea;
            padding-bottom: 10px;
            margin-bottom: 20px;
            font-size: 1.5rem;
        }}
        
        .info-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        
        .info-card {{
            background: #f7fafc;
            padding: 20px;
            border-radius: 8px;
            border-left: 4px solid #667eea;
        }}
        
        .info-card h3 {{
            margin: 0 0 10px 0;
            color: #4a5568;
            font-size: 1rem;
        }}
        
        .info-card p {{
            margin: 0;
            font-size: 1.2rem;
            font-weight: bold;
            color: #667eea;
        }}
        
        .stats-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 8px;
            overflow: hidden;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        
        .stats-table th,
        .stats-table td {{
            padding: 15px;
            text-align: center;
            border-bottom: 1px solid #e2e8f0;
        }}
        
        .stats-table th {{
            background: #667eea;
            color: white;
            font-weight: bold;
        }}
        
        .stats-table tr:hover {{
            background: #f7fafc;
        }}
        
        .summary-box {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 25px;
            border-radius: 10px;
            margin: 20px 0;
        }}
        
        .summary-box h3 {{
            margin: 0 0 15px 0;
            font-size: 1.3rem;
        }}
        
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 30px;
            margin: 30px 0;
        }}
        
        .chart-container {{
            text-align: center;
            background: #f7fafc;
            padding: 20px;
            border-radius: 10px;
        }}
        
        .chart-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
        }}
        
        .footer {{
            text-align: center;
            padding: 20px;
            background: #f7fafc;
            color: #666;
            font-size: 0.9rem;
        }}
        
        @media print {{
            body {{ background: white; }}
            .container {{ box-shadow: none; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 회의 평가 보고서</h1>
            <p>{datetime.now().strftime('%Y년 %m월 %d일 %H:%M')}</p>
        </div>
        
        <div class="content">
            <div class="section">
                <h2>📋 회의 개요</h2>
                <div class="info-grid">
                    <div class="info-card">
                        <h3>회의 주제</h3>
                        <p>{meeting_topic}</p>
                    </div>
                    <div class="info-card">
                        <h3>참여자 수</h3>
                        <p>{participants}명</p>
                    </div>
                    <div class="info-card">
                        <h3>총 발화 수</h3>
                        <p>{sum(stats.get('total_sentences', 0) for stats in speaker_stats.values())}개</p>
                    </div>
                    <div class="info-card">
                        <h3>분석 일시</h3>
                        <p>{datetime.now().strftime('%H:%M')}</p>
                    </div>
                </div>
            </div>
            
            <div class="section">
                <h2>📈 화자별 성과 통계</h2>
                {stats_table}
            </div>
            
            <div class="section">
                <h2>📊 시각화 차트</h2>
                <div class="charts-grid">
                    {chart_images}
                </div>
            </div>
            
            <div class="section">
                <h2>📝 회의 요약</h2>
                <div class="summary-box">
                    <h3>AI 생성 요약</h3>
                    <p>{summary}</p>
                </div>
            </div>
            
            <div class="section">
                <h2>💡 개선 제안</h2>
                {self._generate_recommendations(speaker_stats)}
            </div>
        </div>
        
        <div class="footer">
            <p>이 보고서는 AI 기반 실시간 회의 평가 시스템에 의해 자동 생성되었습니다.</p>
        </div>
    </div>
</body>
</html>
        """
        
        return html_content
    
    def _generate_stats_table(self, speaker_stats: Dict[str, Any]) -> str:
        """통계 테이블 HTML 생성"""
        if not speaker_stats:
            return "<p>통계 데이터가 없습니다.</p>"
        
        table_rows = ""
        for speaker_id, stats in speaker_stats.items():
            table_rows += f"""
            <tr>
                <td><strong>{speaker_id}</strong></td>
                <td>{stats.get('total_sentences', 0)}</td>
                <td>{stats.get('avg_topic_relevance', 0):.1f}</td>
                <td>{stats.get('avg_novelty', 0):.1f}</td>
                <td>{stats.get('contribution_ratio', 0):.1f}%</td>
            </tr>
            """
        
        return f"""
        <table class="stats-table">
            <thead>
                <tr>
                    <th>화자</th>
                    <th>총 발화 수</th>
                    <th>평균 주제일치성</th>
                    <th>평균 신규성</th>
                    <th>기여도 (%)</th>
                </tr>
            </thead>
            <tbody>
                {table_rows}
            </tbody>
        </table>
        """
    
    def _generate_recommendations(self, speaker_stats: Dict[str, Any]) -> str:
        """개선 제안 생성"""
        if not speaker_stats:
            return "<p>개선 제안을 생성할 데이터가 부족합니다.</p>"
        
        recommendations = []
        
        # 주제일치성이 낮은 화자 찾기
        low_topic_speakers = [
            speaker for speaker, stats in speaker_stats.items()
            if stats.get('avg_topic_relevance', 0) < 6
        ]
        
        if low_topic_speakers:
            recommendations.append(
                f"🎯 <strong>주제 집중도 개선</strong>: "
                f"{', '.join(low_topic_speakers)}님은 회의 주제와 더 밀접한 발언을 하시기 바랍니다."
            )
        
        # 신규성이 낮은 화자 찾기
        low_novelty_speakers = [
            speaker for speaker, stats in speaker_stats.items()
            if stats.get('avg_novelty', 0) < 6
        ]
        
        if low_novelty_speakers:
            recommendations.append(
                f"💡 <strong>새로운 아이디어 제시</strong>: "
                f"{', '.join(low_novelty_speakers)}님은 더 참신하고 창의적인 의견을 제시해보세요."
            )
        
        # 기여도가 낮은 화자 찾기
        low_contribution_speakers = [
            speaker for speaker, stats in speaker_stats.items()
            if stats.get('contribution_ratio', 0) < 20
        ]
        
        if low_contribution_speakers:
            recommendations.append(
                f"🗣️ <strong>적극적 참여</strong>: "
                f"{', '.join(low_contribution_speakers)}님은 더 적극적으로 의견을 표현해보세요."
            )
        
        # 기여도가 너무 높은 화자 찾기 (독점 방지)
        high_contribution_speakers = [
            speaker for speaker, stats in speaker_stats.items()
            if stats.get('contribution_ratio', 0) > 50
        ]
        
        if high_contribution_speakers:
            recommendations.append(
                f"🤝 <strong>균형잡힌 논의</strong>: "
                f"{', '.join(high_contribution_speakers)}님은 다른 참여자들의 의견도 들어보는 시간을 가져보세요."
            )
        
        if not recommendations:
            recommendations.append("👏 <strong>훌륭한 회의!</strong> 모든 참여자가 균형있고 질 높은 참여를 보여주었습니다.")
        
        return "<ul>" + "".join(f"<li>{rec}</li>" for rec in recommendations) + "</ul>"

def main():
    """테스트용 메인 함수"""
    # 테스트 데이터
    test_speaker_stats = {
        'speaker_0': {
            'total_sentences': 15,
            'avg_topic_relevance': 7.5,
            'avg_novelty': 6.8,
            'contribution_ratio': 40.0
        },
        'speaker_1': {
            'total_sentences': 12,
            'avg_topic_relevance': 8.2,
            'avg_novelty': 7.1,
            'contribution_ratio': 60.0
        }
    }
    
    test_meeting_data = {
        'config': {
            'meeting_topic': '테스트 회의',
            'num_participants': 2
        }
    }
    
    test_summary = "테스트 회의의 요약입니다. 주요 논의 사항과 결론을 포함합니다."
    
    generator = ReportGenerator()
    report_path = generator.generate_report(test_meeting_data, test_speaker_stats, test_summary)
    print(f"테스트 보고서 생성: {report_path}")

if __name__ == "__main__":
    main() 
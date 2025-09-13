"""
회의 보고서 생성기
JSON, HTML, PDF 형식 지원
"""
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64

logger = logging.getLogger(__name__)

class ReportGenerator:
    """회의 보고서 생성기"""

    def __init__(self, output_dir: Path = None):
        self.output_dir = output_dir or Path("output/reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # 한글 폰트 설정 (macOS)
        plt.rcParams['font.family'] = ['Apple SD Gothic Neo', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        logger.info("ReportGenerator 초기화 완료")

    def generate_json_report(self, evaluation_results: Dict[str, Any]) -> str:
        """JSON 보고서 생성"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"meeting_report_{timestamp}.json"
            filepath = self.output_dir / filename

            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(evaluation_results, f, ensure_ascii=False, indent=2)

            logger.info(f"JSON 보고서 생성: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"JSON 보고서 생성 실패: {e}")
            raise

    def generate_html_report(self, evaluation_results: Dict[str, Any]) -> str:
        """HTML 보고서 생성"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"meeting_report_{timestamp}.html"
            filepath = self.output_dir / filename

            # 차트 생성
            charts = self._generate_charts(evaluation_results)

            # HTML 템플릿
            html_content = self._create_html_template(evaluation_results, charts)

            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(html_content)

            logger.info(f"HTML 보고서 생성: {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"HTML 보고서 생성 실패: {e}")
            raise

    def _generate_charts(self, evaluation_results: Dict[str, Any]) -> Dict[str, str]:
        """차트 생성"""
        charts = {}

        try:
            speaker_stats = evaluation_results.get("speaker_stats", {})
            if not speaker_stats:
                return charts

            # 1. 화자별 발언 수 차트
            speakers = list(speaker_stats.keys())
            statement_counts = [stats["total_statements"] for stats in speaker_stats.values()]

            plt.figure(figsize=(10, 6))
            plt.bar(speakers, statement_counts, color='steelblue', alpha=0.7)
            plt.title('화자별 발언 수', fontsize=14, fontweight='bold')
            plt.xlabel('화자')
            plt.ylabel('발언 수')
            plt.xticks(rotation=45)
            plt.tight_layout()

            charts['statements'] = self._plot_to_base64()

            # 2. 주제일치성 vs 신규성 산점도
            topic_scores = [stats["avg_topic_relevance"] for stats in speaker_stats.values()]
            novelty_scores = [stats["avg_novelty"] for stats in speaker_stats.values()]

            plt.figure(figsize=(10, 8))
            plt.scatter(topic_scores, novelty_scores, s=100, alpha=0.7, color='coral')
            for i, speaker in enumerate(speakers):
                plt.annotate(speaker, (topic_scores[i], novelty_scores[i]),
                           xytext=(5, 5), textcoords='offset points')

            plt.title('주제일치성 vs 신규성', fontsize=14, fontweight='bold')
            plt.xlabel('주제일치성')
            plt.ylabel('신규성')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            charts['scatter'] = self._plot_to_base64()

            # 3. 기여도 파이 차트
            contributions = [stats["total_contribution_ratio"] for stats in speaker_stats.values()]

            plt.figure(figsize=(8, 8))
            plt.pie(contributions, labels=speakers, autopct='%1.1f%%', startangle=90)
            plt.title('화자별 기여도 분포', fontsize=14, fontweight='bold')
            plt.axis('equal')

            charts['pie'] = self._plot_to_base64()

        except Exception as e:
            logger.warning(f"차트 생성 실패: {e}")

        return charts

    def _plot_to_base64(self) -> str:
        """matplotlib 플롯을 base64로 변환"""
        buffer = BytesIO()
        plt.savefig(buffer, format='png', dpi=300, bbox_inches='tight')
        buffer.seek(0)
        plot_data = buffer.getvalue()
        buffer.close()
        plt.close()

        return base64.b64encode(plot_data).decode('utf-8')

    def _create_html_template(self, evaluation_results: Dict[str, Any], charts: Dict[str, str]) -> str:
        """HTML 템플릿 생성"""
        overall_stats = evaluation_results.get("overall_stats", {})
        speaker_stats = evaluation_results.get("speaker_stats", {})
        meeting_topic = evaluation_results.get("meeting_topic", "알 수 없음")
        timestamp = evaluation_results.get("timestamp", datetime.now().isoformat())

        return f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>회의 평가 보고서</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .header {{ text-align: center; margin-bottom: 40px; border-bottom: 2px solid #eee; padding-bottom: 20px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 30px 0; }}
        .stat-box {{ background: #f8f9fa; padding: 20px; border-radius: 6px; text-align: center; }}
        .stat-number {{ font-size: 2em; font-weight: bold; color: #2c3e50; }}
        .stat-label {{ color: #7f8c8d; margin-top: 5px; }}
        .chart {{ text-align: center; margin: 40px 0; }}
        .chart img {{ max-width: 100%; height: auto; }}
        .speaker-table {{ width: 100%; border-collapse: collapse; margin: 30px 0; }}
        .speaker-table th, .speaker-table td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        .speaker-table th {{ background: #f1f3f4; font-weight: 600; }}
        .score {{ padding: 4px 8px; border-radius: 4px; font-weight: bold; color: white; }}
        .score-high {{ background: #27ae60; }}
        .score-medium {{ background: #f39c12; }}
        .score-low {{ background: #e74c3c; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 회의 평가 보고서</h1>
            <h2>{meeting_topic}</h2>
            <p>생성일시: {timestamp}</p>
        </div>

        <div class="stats-grid">
            <div class="stat-box">
                <div class="stat-number">{overall_stats.get('total_evaluations', 0)}</div>
                <div class="stat-label">총 발언 수</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{overall_stats.get('total_speakers', 0)}</div>
                <div class="stat-label">참여 화자 수</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{overall_stats.get('avg_topic_relevance', 0):.1f}</div>
                <div class="stat-label">평균 주제일치성</div>
            </div>
            <div class="stat-box">
                <div class="stat-number">{overall_stats.get('avg_novelty', 0):.1f}</div>
                <div class="stat-label">평균 신규성</div>
            </div>
        </div>

        {self._generate_speaker_table_html(speaker_stats)}

        {self._generate_charts_html(charts)}

        <div style="margin-top: 40px; text-align: center; color: #7f8c8d; border-top: 1px solid #eee; padding-top: 20px;">
            <p>🤖 MeetingProgram - Google Gemma-3-270M 기반 실시간 회의 평가 시스템</p>
        </div>
    </div>
</body>
</html>"""

    def _generate_speaker_table_html(self, speaker_stats: Dict[str, Any]) -> str:
        """화자별 통계 테이블 HTML 생성"""
        if not speaker_stats:
            return "<p>화자 데이터가 없습니다.</p>"

        rows = ""
        for speaker_id, stats in speaker_stats.items():
            topic_class = self._get_score_class(stats["avg_topic_relevance"])
            novelty_class = self._get_score_class(stats["avg_novelty"])

            rows += f"""
            <tr>
                <td><strong>{speaker_id}</strong></td>
                <td>{stats["total_statements"]}</td>
                <td><span class="score {topic_class}">{stats["avg_topic_relevance"]:.1f}</span></td>
                <td><span class="score {novelty_class}">{stats["avg_novelty"]:.1f}</span></td>
                <td>{stats["total_contribution_ratio"]:.1f}%</td>
            </tr>
            """

        return f"""
        <h3>화자별 상세 통계</h3>
        <table class="speaker-table">
            <thead>
                <tr>
                    <th>화자</th>
                    <th>발언 수</th>
                    <th>주제일치성</th>
                    <th>신규성</th>
                    <th>기여도</th>
                </tr>
            </thead>
            <tbody>
                {rows}
            </tbody>
        </table>
        """

    def _generate_charts_html(self, charts: Dict[str, str]) -> str:
        """차트 HTML 생성"""
        html = ""
        chart_titles = {
            'statements': '화자별 발언 수',
            'scatter': '주제일치성 vs 신규성',
            'pie': '화자별 기여도 분포'
        }

        for chart_key, chart_data in charts.items():
            title = chart_titles.get(chart_key, chart_key)
            html += f"""
            <div class="chart">
                <h3>{title}</h3>
                <img src="data:image/png;base64,{chart_data}" alt="{title}">
            </div>
            """

        return html

    def _get_score_class(self, score: float) -> str:
        """점수에 따른 CSS 클래스 반환"""
        if score >= 7:
            return "score-high"
        elif score >= 5:
            return "score-medium"
        else:
            return "score-low"

if __name__ == "__main__":
    # 테스트 코드
    test_data = {
        "meeting_topic": "AI 기술 발전 방향",
        "timestamp": datetime.now().isoformat(),
        "overall_stats": {
            "total_evaluations": 15,
            "total_speakers": 3,
            "avg_topic_relevance": 7.2,
            "avg_novelty": 6.8
        },
        "speaker_stats": {
            "speaker_1": {
                "total_statements": 7,
                "avg_topic_relevance": 7.5,
                "avg_novelty": 6.2,
                "total_contribution_ratio": 46.7
            },
            "speaker_2": {
                "total_statements": 5,
                "avg_topic_relevance": 6.8,
                "avg_novelty": 7.1,
                "total_contribution_ratio": 33.3
            },
            "speaker_3": {
                "total_statements": 3,
                "avg_topic_relevance": 7.3,
                "avg_novelty": 7.4,
                "total_contribution_ratio": 20.0
            }
        }
    }

    generator = ReportGenerator()
    try:
        json_path = generator.generate_json_report(test_data)
        print(f"✅ JSON 보고서: {json_path}")

        html_path = generator.generate_html_report(test_data)
        print(f"✅ HTML 보고서: {html_path}")

    except Exception as e:
        print(f"❌ 테스트 실패: {e}")
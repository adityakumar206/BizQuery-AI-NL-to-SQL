"""
BizQuery AI - Multi-Agent System with 2 LLMs
Agent 1: GPT-4 (SQL Generation)
Agent 2: Claude (Insight Generation)
"""

import streamlit as st
import pandas as pd
import sqlite3
from datetime import datetime
import os

# Import for both LLMs
from langchain_community.utilities import SQLDatabase
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_community.agent_toolkits import create_sql_agent
import plotly.express as px

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="BizQuery AI - Dual LLM",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS
# ============================================================================

st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .llm-badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        font-size: 11px;
        font-weight: bold;
        margin: 2px;
    }
    .gpt4-badge {
        background-color: #10a37f;
        color: white;
    }
    .claude-badge {
        background-color: #c17c5a;
        color: white;
    }
    .insight-box {
        background-color: #fff8e1;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    .query-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE
# ============================================================================

if 'query_history' not in st.session_state:
    st.session_state.query_history = []
if 'current_result' not in st.session_state:
    st.session_state.current_result = None

# ============================================================================
# CONFIGURATION
# ============================================================================

DB_PATH = "retail_sales.db"

# ============================================================================
# INITIALIZE DUAL-AGENT SYSTEM
# ============================================================================

@st.cache_resource
def init_dual_agent_system():
    """Initialize both GPT-4 and Claude agents"""
    try:
        # Get API keys
        openai_key = st.secrets.get("OPENAI_API_KEY", os.getenv("OPENAI_API_KEY"))
        claude_key = st.secrets.get("ANTHROPIC_API_KEY", os.getenv("ANTHROPIC_API_KEY"))
        
        if not openai_key or not claude_key:
            st.error("⚠️ Both OpenAI and Anthropic API keys required")
            return None, None
        
        os.environ["OPENAI_API_KEY"] = openai_key
        os.environ["ANTHROPIC_API_KEY"] = claude_key
        
        # Initialize database
        db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
        
        # Agent 1: GPT-4 for SQL Generation
        gpt4_llm = ChatOpenAI(model="gpt-4", temperature=0)
        sql_agent = create_sql_agent(
            llm=gpt4_llm,
            db=db,
            agent_type="openai-tools",
            verbose=False
        )
        
        # Agent 2: Claude for Insights
        claude_llm = ChatAnthropic(
            model="claude-sonnet-4-20250514",
            temperature=0.3  # Slightly higher for creative insights
        )
        
        return sql_agent, claude_llm
        
    except Exception as e:
        st.error(f"Error initializing agents: {e}")
        return None, None

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def analyze_dataframe(df):
    """Determine best chart type"""
    if df is None or len(df) == 0:
        return None
    
    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    text_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if len(df.columns) == 2 and numeric_cols and text_cols:
        if 'percent' in str(df.columns).lower() or len(df) <= 6:
            return {'type': 'pie', 'x': text_cols[0], 'y': numeric_cols[0]}
        return {'type': 'bar', 'x': text_cols[0], 'y': numeric_cols[0]}
    
    return {'type': 'table'}

def create_visualization(df, question):
    """Create appropriate visualization"""
    if df is None or len(df) == 0:
        return None
    
    analysis = analyze_dataframe(df)
    
    if analysis is None or analysis['type'] == 'table':
        return None
    
    if analysis['type'] == 'bar':
        fig = px.bar(
            df,
            x=analysis['x'],
            y=analysis['y'],
            title=question,
            text=analysis['y'],
            color=analysis['y'],
            color_continuous_scale='Blues'
        )
        fig.update_traces(texttemplate='%{text:.2s}', textposition='outside')
        
    elif analysis['type'] == 'pie':
        fig = px.pie(
            df,
            names=analysis['x'],
            values=analysis['y'],
            title=question,
            hole=0.3
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        
    else:
        return None
    
    fig.update_layout(height=400)
    return fig

# ============================================================================
# DUAL-AGENT QUERY EXECUTION
# ============================================================================

def generate_insights_with_claude(question, df, claude_llm):
    """Use Claude to generate business insights from query results"""
    if df is None or len(df) == 0:
        return "No data available for insight generation."
    
    try:
        # Prepare data summary for Claude
        data_summary = df.head(10).to_string(index=False)
        
        insight_prompt = f"""You are a business analyst reviewing query results. 

Original Question: {question}

Data Results:
{data_summary}

Provide a concise 2-3 sentence business insight that:
1. Highlights the key finding
2. Explains what it means for the business
3. Suggests one actionable recommendation

Be specific with numbers and trends. Focus on business value, not technical details."""

        response = claude_llm.invoke(insight_prompt)
        return response.content
        
    except Exception as e:
        return f"Could not generate insights: {e}"

def execute_dual_agent_query(question, sql_agent, claude_llm):
    """Execute query using both agents"""
    try:
        # AGENT 1: GPT-4 generates and executes SQL
        with st.spinner("🤖 Agent 1 (GPT-4): Generating SQL query..."):
            result = sql_agent.invoke({"input": question})
            answer = result.get('output', 'No result')
        
        # Try to get DataFrame
        df = None
        question_lower = question.lower()
        
        try:
            conn = sqlite3.connect(DB_PATH)
            
            # Pattern matching for common queries
            if 'revenue by region' in question_lower:
                sql = "SELECT region, ROUND(SUM(revenue), 2) as total_revenue FROM sales GROUP BY region ORDER BY total_revenue DESC"
                df = pd.read_sql_query(sql, conn)
                
            elif 'top' in question_lower and 'product' in question_lower:
                sql = """
                SELECT p.name, p.category, ROUND(SUM(s.revenue), 2) as total_revenue 
                FROM sales s 
                JOIN products p ON s.product_id = p.product_id 
                GROUP BY p.product_id 
                ORDER BY total_revenue DESC 
                LIMIT 5
                """
                df = pd.read_sql_query(sql, conn)
                
            elif 'category' in question_lower and 'revenue' in question_lower:
                sql = """
                SELECT p.category, ROUND(SUM(s.revenue), 2) as total_revenue 
                FROM sales s 
                JOIN products p ON s.product_id = p.product_id 
                GROUP BY p.category 
                ORDER BY total_revenue DESC
                """
                df = pd.read_sql_query(sql, conn)
                
            elif 'customer' in question_lower and 'segment' in question_lower:
                sql = "SELECT segment, COUNT(*) as customer_count FROM customers GROUP BY segment ORDER BY customer_count DESC"
                df = pd.read_sql_query(sql, conn)
                
            elif 'store type' in question_lower or 'store_type' in question_lower:
                sql = """
                SELECT s.store_type, ROUND(SUM(sa.revenue), 2) as total_revenue 
                FROM sales sa 
                JOIN stores s ON sa.store_id = s.store_id 
                GROUP BY s.store_type 
                ORDER BY total_revenue DESC
                """
                df = pd.read_sql_query(sql, conn)
            
            conn.close()
            
        except Exception as e:
            if conn:
                conn.close()
            st.warning(f"Visualization not available: {e}")
        
        # AGENT 2: Claude generates business insights
        insights = None
        if df is not None and len(df) > 0:
            with st.spinner("🧠 Agent 2 (Claude): Analyzing results and generating insights..."):
                insights = generate_insights_with_claude(question, df, claude_llm)
        
        return {
            'question': question,
            'answer': answer,
            'dataframe': df,
            'insights': insights,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'success': True
        }
        
    except Exception as e:
        return {
            'question': question,
            'answer': f"Error: {str(e)}",
            'dataframe': None,
            'insights': None,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'success': False
        }

# ============================================================================
# SAMPLE QUESTIONS
# ============================================================================

SAMPLE_QUESTIONS = [
    "What's the total revenue by region?",
    "Show me the top 5 best selling products",
    "Which product category generates the most revenue?",
    "How many customers are in each segment?",
    "Show sales during the holiday season",
    "What's the performance of Electronics in the North region?",
    "Compare revenue between store types",
    "What's the average transaction value?",
]

# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Header
    st.markdown('<h1 class="main-header">📊 BizQuery AI</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Multi-Agent Business Intelligence with GPT-4 + Claude</p>', unsafe_allow_html=True)
    
    # Show LLM badges
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        st.markdown(
            '<div style="text-align: center;">'
            '<span class="llm-badge gpt4-badge">Agent 1: GPT-4 (SQL)</span> '
            '<span class="llm-badge claude-badge">Agent 2: Claude (Insights)</span>'
            '</div>',
            unsafe_allow_html=True
        )
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API Keys
        st.subheader("🔑 API Keys")
        if not os.getenv("OPENAI_API_KEY"):
            openai_key = st.text_input("OpenAI API Key", type="password")
            if openai_key:
                os.environ["OPENAI_API_KEY"] = openai_key
        else:
            st.success("✅ OpenAI key loaded")
            
        if not os.getenv("ANTHROPIC_API_KEY"):
            claude_key = st.text_input("Anthropic API Key", type="password")
            if claude_key:
                os.environ["ANTHROPIC_API_KEY"] = claude_key
        else:
            st.success("✅ Anthropic key loaded")
        
        st.divider()
        
        # Database stats
        st.header("📊 Database Stats")
        try:
            conn = sqlite3.connect(DB_PATH)
            
            tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table'", conn)
            st.metric("Tables", len(tables))
            
            sales_count = pd.read_sql_query("SELECT COUNT(*) as count FROM sales", conn)
            st.metric("Total Sales", f"{sales_count['count'][0]:,}")
            
            total_revenue = pd.read_sql_query("SELECT SUM(revenue) as total FROM sales", conn)
            st.metric("Total Revenue", f"${total_revenue['total'][0]:,.2f}")
            
            conn.close()
        except Exception as e:
            st.error(f"Database error: {e}")
        
        st.divider()
        
        # Query history
        st.header("📝 Recent Queries")
        if st.session_state.query_history:
            for i, query in enumerate(reversed(st.session_state.query_history[-5:]), 1):
                if st.button(f"{i}. {query['question'][:30]}...", key=f"history_{i}"):
                    st.session_state.current_result = query
        else:
            st.info("No queries yet")
        
        if st.button("🗑️ Clear History"):
            st.session_state.query_history = []
            st.session_state.current_result = None
            st.rerun()
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("💬 Ask a Question")
        
        question = st.text_input(
            "What would you like to know?",
            placeholder="e.g., What's the total revenue by region?",
            label_visibility="collapsed"
        )
        
        col_btn1, col_btn2 = st.columns([1, 4])
        with col_btn1:
            submit_btn = st.button("🔍 Ask", type="primary", use_container_width=True)
        with col_btn2:
            if st.button("✨ Show Examples", use_container_width=True):
                st.session_state.show_examples = True
        
        if st.session_state.get('show_examples', False):
            st.info("💡 Click any question below to use it:")
            cols = st.columns(2)
            for idx, sample in enumerate(SAMPLE_QUESTIONS):
                with cols[idx % 2]:
                    if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                        question = sample
                        submit_btn = True
                        st.session_state.show_examples = False
    
    with col2:
        st.header("ℹ️ About")
        st.info("""
        **BizQuery AI** uses two specialized AI agents:
        
        🤖 **Agent 1 (GPT-4)**
        Converts questions to SQL queries
        
        🧠 **Agent 2 (Claude)**
        Generates business insights from results
        
        Ask questions in plain English!
        """)
    
    # Execute query with dual agents
    if submit_btn and question:
        sql_agent, claude_llm = init_dual_agent_system()
        
        if sql_agent and claude_llm:
            result = execute_dual_agent_query(question, sql_agent, claude_llm)
            st.session_state.current_result = result
            st.session_state.query_history.append(result)
    
    # Display results
    if st.session_state.current_result:
        result = st.session_state.current_result
        
        st.divider()
        st.header("📊 Results")
        
        # Question and timestamp
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**Question:** {result['question']}")
        with col2:
            st.caption(f"🕐 {result['timestamp']}")
        
        # GPT-4 Answer
        st.markdown('<div class="query-box">', unsafe_allow_html=True)
        st.markdown(
            f'<span class="llm-badge gpt4-badge">GPT-4</span> **SQL Query Result:**',
            unsafe_allow_html=True
        )
        st.markdown(f"{result['answer']}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Claude Insights
        if result['insights']:
            st.markdown('<div class="insight-box">', unsafe_allow_html=True)
            st.markdown(
                f'<span class="llm-badge claude-badge">Claude</span> **Business Insights:**',
                unsafe_allow_html=True
            )
            st.markdown(f"{result['insights']}")
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Visualization and data
        if result['dataframe'] is not None and len(result['dataframe']) > 0:
            df = result['dataframe']
            
            tab1, tab2 = st.tabs(["📈 Visualization", "📋 Data Table"])
            
            with tab1:
                fig = create_visualization(df, result['question'])
                if fig:
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("📊 Table view")
                    st.dataframe(df, use_container_width=True)
            
            with tab2:
                st.dataframe(df, use_container_width=True)
                
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"query_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        # Success indicator
        if result['success']:
            st.success("✅ Query executed successfully by dual-agent system")
        else:
            st.error("❌ Query failed")

if __name__ == "__main__":
    main()
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 1rem;'>
        <p>Built with ❤️ using Multi-Agent AI System</p>
        <p><span class="llm-badge gpt4-badge">GPT-4</span> + <span class="llm-badge claude-badge">Claude Sonnet 4</span> + Streamlit</p>
    </div>
    """, unsafe_allow_html=True)
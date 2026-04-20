from mcp.server.fastmcp import FastMCP
from app import generate_youtube_script, generate_research_brief, get_realtime_info

mcp = FastMCP("This is a YouTube content creation agent for creating YouTube scripts from topics you provide.")

@mcp.tool()
async def get_latest_info_mcp(query: str):
    return get_realtime_info(query)

@mcp.tool()
async def get_research_brief_mcp(query: str):
    source_info = get_realtime_info(query)
    if not source_info:
        return {"error": "Could not fetch real-time information."}

    research_brief = generate_research_brief(query, source_info)
    return {
        "query": query,
        "source_info": source_info,
        "research_brief": research_brief,
    }


@mcp.tool()
async def get_video_script_from_brief_mcp(query: str, research_brief: str, backend: str = "OpenAI"):
    selected_backend = backend if backend in ("OpenAI", "Ollama", "Auto") else "OpenAI"
    video_script = generate_youtube_script(query, research_brief, selected_backend)
    if not video_script:
        return {"error": "Could not generate video script."}

    return {"query": query, "backend": selected_backend, "video_script": video_script}


@mcp.tool()
async def get_video_script_mcp(query: str, backend: str = "OpenAI"):
    source_info = get_realtime_info(query)
    if not source_info:
        return {"error": "Could not fetch real-time information."}

    research_brief = generate_research_brief(query, source_info)
    selected_backend = backend if backend in ("OpenAI", "Ollama", "Auto") else "OpenAI"
    video_script = generate_youtube_script(query, research_brief, selected_backend)
    if not video_script:
        return {"error": "Could not generate video script."}

    return {
        "query": query,
        "backend": selected_backend,
        "source_info": source_info,
        "research_brief": research_brief,
        "video_script": video_script,
    }

if __name__ == "__main__":
    mcp.run(transport="stdio")


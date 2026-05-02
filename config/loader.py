from lxml import etree
import os


def load_xml_file(file_path: str) -> bytes:
    with open(file_path, "rb") as f:
        return f.read()


def parse_xml(xml_content: bytes):
    return etree.XML(xml_content)


def get_value(tree, xpath_expr: str) -> str:
    elements = tree.xpath(xpath_expr)
    if not elements:
        raise ValueError(f"XPath not found: {xpath_expr}")
    return elements[0].text


def load_config(file_path: str = "config/PolicyConfig.xml") -> dict:
    xml_content = load_xml_file(file_path)
    tree = parse_xml(xml_content)

    env = get_value(tree, "/Configuration/ActiveEnvironment")
    base = f"/Configuration/{env}"

    cfg = {
        "openai_api_key":            get_value(tree, f"{base}/OpenAiApiKey"),
        "pinecone_api_key":          get_value(tree, f"{base}/PineconeApiKey"),
        "pinecone_index_name":       get_value(tree, f"{base}/PineconeIndexName"),
        "contextual_model_name":     get_value(tree, f"{base}/ContextualOpenAiModelName"),
        "contextual_temperature":    float(get_value(tree, f"{base}/ContextualTemperature")),
        "final_temperature":         float(get_value(tree, f"{base}/FinalTemperature")),
        "retrieved_documents":       int(get_value(tree, f"{base}/RetrievedDocuments")),
        "context_limit":             int(get_value(tree, f"{base}/CLimit")),
        "mongodb_connection_string": get_value(tree, f"{base}/MongoDBConnectionString"),
        "mongodb_database_name":     get_value(tree, f"{base}/MongoDBDatabaseName"),
        "mongodb_collection_name":   get_value(tree, f"{base}/MongoDBCollectionName"),
        "langchain_tracing_v2":      get_value(tree, f"{base}/LangchainTracingV2"),
        "langchain_endpoint":        get_value(tree, f"{base}/LangchainEndpoint"),
        "langchain_api_key":         get_value(tree, f"{base}/LangchainApiKey"),
        "langsmith_project":         get_value(tree, f"{base}/LangsmithProject"),
    }

    # Set env vars needed by LangChain/OpenAI SDKs
    os.environ["OPENAI_API_KEY"]         = cfg["openai_api_key"]
    os.environ["PINECONE_API_KEY"]       = cfg["pinecone_api_key"]
    os.environ["LANGCHAIN_TRACING_V2"]   = cfg["langchain_tracing_v2"]
    os.environ["LANGCHAIN_API_KEY"]      = cfg["langchain_api_key"]
    os.environ["LANGCHAIN_PROJECT"]      = cfg["langsmith_project"]

    return cfg
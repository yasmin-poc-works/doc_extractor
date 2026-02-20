import boto3
import json
import os
import re
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import SystemMessage, HumanMessage
from langchain.agents import Tool, initialize_agent, AgentType
from langchain.tools import tool

load_dotenv()


llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  # or "gemini-1.5-pro" if you want higher quality
    temperature=0,
    google_api_key=os.environ["GEMINI_API_KEY"]  # or set it inline
)


def detect_text_from_image(image_path):

    """
    Extract the text data from image using Amazon rekognition.
    """
    rekognition_client =boto3.client('rekognition')

    with open(image_path, 'rb') as image:
        image_bytes = image.read()

    response = rekognition_client.detect_text(Image={'Bytes': image_bytes})

    textDetections = response['TextDetections']

    ext_text = [text['DetectedText'] for text in textDetections
                         if text['Type'] == "LINE"]

    return ext_text


def extract_insurance_info(lines):
    """
    Extracts the following fields from the OCR text:
    insurance provider, name, member_id, group_number, rxbin, rxpcn, rxgrp
    """
    joined = " ".join(lines)
    joined_with_newlines = "\n".join(lines)
    prompt = f"""
        You are an intelligent data extraction agent. Extract the following structured fields from the OCR text of a U.S.-based health insurance card. The information may appear anywhere in the text, in various formats, or under alternate field names. Your goal is to populate as many of the following fields as possible:

        Fields to extract:
        - "insurance_provider": Name of the insurance company (e.g., UnitedHealthcare, Aetna, Blue Cross Blue Shield).
        - "name": Full name of the policy holder (can also appear as "Member", "Subscriber", or "Insured").
        - "member_id": The member identification number (can also appear as "Member ID", "Subscriber ID", "Identification Number", or just "ID").
        - "group_number": The group or employer plan number (may appear as "Group #", "Group No", "Grp No").
        - "rxbin": The BIN number for prescriptions (may appear as "Rx Bin", "Rx BIN", "BIN").
        - "rxpcn": The PCN number for prescriptions (may appear as "Rx PCN").
        - "rxgrp": The Rx Group number (may appear as "Rx Grp", "Rx Group").

        OCR TEXT:
        ---
        {joined_with_newlines}
        ---

        if the field is null, check with the OCR text below:

        {joined}

        If any field is not present or clearly extractable, return **null** for that field.

        Return the result strictly in **valid compact JSON** format like this:

        "insurance_provider": "...",
        "name": "...",
        "member_id": "...",
        "group_number": "...",
        "rxbin": "...",
        "rxpcn": "...",
        "rxgrp": "..."

        Return only the JSON. Do not include any introductory sentences, explanations, or markdown formatting like ```json.
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return response.content

def clean_llm_output(text):
    # Remove triple backtick block (e.g., ```json ... ```)
    return re.sub(r"^```json\s*|```$", "", text.strip(), flags=re.MULTILINE)


def extract_insurance_data_from_image(image_path: str) -> str:
    """Given an image path, extract structured insurance fields from the insurance card."""
    lines = detect_text_from_image(image_path)
    print(lines)
    if not lines:
        return json.dumps({"error": "No text found in OCR"})
    result = extract_insurance_info(lines)
    cleaned_result = clean_llm_output(result)
    parsed_result = json.loads(cleaned_result)
    return parsed_result


if __name__ == "__main__":

    # image_path = "sample_imgs/united_healthcare_1.png"
    # image_path = "sample_imgs/united_healthcare_2.png"
    image_path = "sample_imgs/cvs_caremark.jpg"

    result = extract_insurance_data_from_image(image_path)
    print(json.dumps(result, indent=4))

    with open("aws_extraction/result.json", "w") as f:
        f.write(json.dumps(result, indent=4))

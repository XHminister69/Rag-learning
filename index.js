import express from "express"
import dotenv from "dotenv"
dotenv.config()
import { GoogleGenAI } from "@google/genai"
import { ChatGroq } from "@langchain/groq"
import fs from "fs"
import { PDFParse } from "pdf-parse"
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai"
import { QdrantVectorStore } from "@langchain/qdrant";
import { SystemMessage,HumanMessage} from "@langchain/core/messages"

const ai= new GoogleGenAI({})
const app=express()
app.use(express.json())
const port=process.env.PORT||69

const llm=new ChatGroq({
    model:"openai/gpt-oss-120b",
    temperature:0.7,
})

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "gemini-embedding-001", // 768 dimensions
  taskType: TaskType.RETRIEVAL_DOCUMENT,
  title: "Document title",
});

const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
  url: process.env.QDRANT_URL,
  collectionName: "grocery-store",
}); 

const upload= async ()=>{
    const filePath="./knowledge.pdf"
    const buffer= fs.readFileSync(filePath)
    const pdfresult=  new PDFParse({data:buffer})
    const result=await pdfresult.getText() 
    const text=result.text
    const splitter = new RecursiveCharacterTextSplitter({
        chunkSize:1000,
        chunkOverlap:200
        })

    const docs = await splitter.createDocuments([text])    
    console.log(docs)
    await vectorStore.addDocuments(docs)
}



app.post("/ai",async (req,res)=>{
const {input} = req.body
const docs =await vectorStore.similaritySearch(input,5)
const context = docs.map((d)=> d.pageContent).join("/n")
const response = await llm.invoke([
    new SystemMessage(`you are an ai assitant which is used to learn rag so firstly for answer check in context and if relevant context not found then answer from your trained data
        context:
        ${context}`),
        new HumanMessage(input)
]
)
return res.json({
"ai:":response.content
})

})




app.listen(port,()=>{
console.log(`server started at port ${port}`)
})
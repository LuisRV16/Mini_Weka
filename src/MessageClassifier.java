import weka.classifiers.Classifier;
import weka.classifiers.Evaluation;
import weka.classifiers.bayes.NaiveBayes;
import weka.classifiers.trees.J48;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.converters.CSVLoader;
import weka.filters.Filter;
import weka.filters.unsupervised.attribute.NumericToNominal;
import weka.filters.unsupervised.attribute.Remove;

import java.io.File;
import java.io.Serializable;
import java.util.List;

public class MessageClassifier implements Serializable {

    private static final long serialVersionUID = 1L;

    private Instances m_DataHeader;
    private Classifier m_Classifier;

    public void train(List<String> csvFilePaths, String nombreClasificador) throws Exception {
        
        if (nombreClasificador.equals("J48")) {
            m_Classifier = new J48();
        } else if (nombreClasificador.equals("Naive Bayes")) {
            m_Classifier = new NaiveBayes();
        } else {
            throw new Exception("Clasificador '" + nombreClasificador + "' no reconocido.");
        }

        Instances combinedData = null;
        for (String csvFilePath : csvFilePaths) {
            CSVLoader loader = new CSVLoader();
            loader.setSource(new File(csvFilePath));
            Instances data = loader.getDataSet();

           
            if (data.numAttributes() < 2) { 
                throw new Exception("Error: El CSV debe tener al menos 2 columnas.");
            }

            if (data.attribute(0).isNumeric()) {
                NumericToNominal converter = new NumericToNominal();
                converter.setAttributeIndices("first");
                converter.setInputFormat(data);
                data = Filter.useFilter(data, converter);
            }
            
           
            if (data.numAttributes() > 4) {
                Remove removeFilter = new Remove();
                removeFilter.setAttributeIndices("5-last"); 
                removeFilter.setInputFormat(data);
                data = Filter.useFilter(data, removeFilter);
            }
            // =======================================================
            
            data.setClassIndex(0);

            if (combinedData == null) {
                combinedData = new Instances(data);
            } else {
                for (Instance inst : data) {
                    combinedData.add(inst);
                }
            }
        }

        m_Classifier.buildClassifier(combinedData);
        m_DataHeader = new Instances(combinedData, 0);
    }

    public String evaluate(List<String> csvFilePaths) throws Exception {
        if (m_Classifier == null || m_DataHeader == null) {
            throw new Exception("El modelo debe ser entrenado antes de poder evaluar.");
        }

        Evaluation eval = new Evaluation(m_DataHeader);
        for (String csvFilePath : csvFilePaths) {
            CSVLoader loader = new CSVLoader();
            loader.setSource(new File(csvFilePath));
            Instances testData = loader.getDataSet();

            if (testData.numAttributes() < 2) {
                throw new Exception("Error: El CSV de prueba debe tener al menos 2 columnas.");
            }
            
            if (testData.attribute(0).isNumeric()) {
                NumericToNominal converter = new NumericToNominal();
                converter.setAttributeIndices("first");
                converter.setInputFormat(testData);
                testData = Filter.useFilter(testData, converter);
            }

        
            if (testData.numAttributes() > 4) {
                Remove removeFilter = new Remove();
                removeFilter.setAttributeIndices("5-last");
                removeFilter.setInputFormat(testData);
                testData = Filter.useFilter(testData, removeFilter);
            }

            testData.setClassIndex(0);

            for (int i = 0; i < testData.numInstances(); i++) {
                double prediction = m_Classifier.classifyInstance(testData.instance(i));
                eval.evaluateModelOnce(prediction, testData.instance(i));
            }
        }

        return eval.toSummaryString("=== Resumen de Evaluación ===\n", false)
                + "\n" + eval.toMatrixString("=== Matriz de Confusión ===\n");
    }
}
import javax.swing.*;
import java.awt.*;
import java.io.File;
import java.util.List;

public class Weka extends JFrame {

    private JButton btnEntrenamiento, btnModelo, btnPrueba, btnResultado;
    private JTextArea txtResultado;
    private File archivoEntrenamiento;
    private File archivoPrueba;
    private MessageClassifier messageClassifier;

    // --- Componente para seleccionar el clasificador ---
    private JComboBox<String> cmbClasificador;

    public Weka() {
        setTitle("Mini Interfaz Weka");
        setDefaultCloseOperation(EXIT_ON_CLOSE);
        setSize(500, 400);
        setLocationRelativeTo(null);
        setLayout(new BorderLayout(5, 5));

        messageClassifier = new MessageClassifier();

        // --- Panel Superior para Configuración ---
        JPanel panelSuperior = new JPanel(new FlowLayout(FlowLayout.LEFT));
        panelSuperior.setBorder(BorderFactory.createTitledBorder("Configuración del Modelo"));

        // --- Creamos y añadimos el menú desplegable ---
        panelSuperior.add(new JLabel("Seleccionar Clasificador:"));
        cmbClasificador = new JComboBox<>(new String[]{"J48", "Naive Bayes"});
        panelSuperior.add(cmbClasificador);
        add(panelSuperior, BorderLayout.NORTH); // Lo ponemos arriba

        // --- Área de texto para mostrar resultados ---
        txtResultado = new JTextArea();
        txtResultado.setEditable(false);
        add(new JScrollPane(txtResultado), BorderLayout.CENTER);

        // --- Panel de botones ---
        JPanel panelBotones = new JPanel(new GridLayout(4, 1, 5, 5));
        btnEntrenamiento = new JButton("1. Leer archivo de entrenamiento (.csv)");
        btnModelo = new JButton("2. Entrenar el modelo");
        btnPrueba = new JButton("3. Leer archivo de prueba (.csv)");
        btnResultado = new JButton("4. Evaluar y ver resultado");

        panelBotones.add(btnEntrenamiento);
        panelBotones.add(btnModelo);
        panelBotones.add(btnPrueba);
        panelBotones.add(btnResultado);
        add(panelBotones, BorderLayout.SOUTH);

        // --- Acciones de los botones ---
        btnEntrenamiento.addActionListener(e -> cargarArchivoEntrenamiento());
        btnModelo.addActionListener(e -> crearModelo());
        btnPrueba.addActionListener(e -> cargarArchivoPrueba());
        btnResultado.addActionListener(e -> mostrarResultado());
    }

    private void cargarArchivoEntrenamiento() {
        JFileChooser fileChooser = new JFileChooser();
        if (fileChooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) {
            archivoEntrenamiento = fileChooser.getSelectedFile();
            txtResultado.append("Archivo de entrenamiento cargado: " + archivoEntrenamiento.getName() + "\n");
        }
    }

    private void crearModelo() {
        if (archivoEntrenamiento == null) {
            JOptionPane.showMessageDialog(this, "Primero selecciona el archivo de entrenamiento");
            return;
        }
        try {
            // Obtenemos el clasificador seleccionado del menú
            String clasificadorSeleccionado = (String) cmbClasificador.getSelectedItem();
            
            txtResultado.append("Entrenando modelo con " + clasificadorSeleccionado + "... esto puede tardar.\n");

            // Pasamos el nombre del clasificador al método train()
            messageClassifier.train(List.of(archivoEntrenamiento.getAbsolutePath()), clasificadorSeleccionado);
            
            txtResultado.append("Modelo entrenado con éxito.\n");
        } catch (Exception ex) {
            ex.printStackTrace();
            txtResultado.append("Error al entrenar el modelo: " + ex.getMessage() + "\n");
        }
    }

    private void cargarArchivoPrueba() {
        JFileChooser fileChooser = new JFileChooser();
        if (fileChooser.showOpenDialog(this) == JFileChooser.APPROVE_OPTION) {
            archivoPrueba = fileChooser.getSelectedFile();
            txtResultado.append("Archivo de prueba cargado: " + archivoPrueba.getName() + "\n");
        }
    }

    private void mostrarResultado() {
        if (archivoPrueba == null) {
            JOptionPane.showMessageDialog(this, "Primero selecciona el archivo de prueba");
            return;
        }
        try {
            txtResultado.append("Evaluando el modelo con los datos de prueba...\n");
            String resumen = messageClassifier.evaluate(List.of(archivoPrueba.getAbsolutePath()));
            txtResultado.append("=========================================\n");
            txtResultado.append(resumen + "\n");
            txtResultado.append("=========================================\n");

        } catch (Exception ex) {
            ex.printStackTrace();
            txtResultado.append("Error al evaluar el modelo: " + ex.getMessage() + "\n");
        }
    }

    public static void main(String[] args) {
        SwingUtilities.invokeLater(() -> new Weka().setVisible(true));
    }
}
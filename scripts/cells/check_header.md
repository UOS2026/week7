### 3.5 Layer-by-Layer Check Against the Fixed Specification (added)

The output-shape check above only tests the final shapes. The cell below walks through the five blocks of each network and asserts the layer type, channels, kernel/stride/padding, BatchNorm placement, activation and intermediate output shape of every block against the tables in Sections 2.1 and 2.2.
